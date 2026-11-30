"""Phase 3: empirical first-passage probability of ruin.

Design
------
Start dates s: first trading day of each month (config empirical.rolling_start_frequency).
For each s and horizon T (H = 252·T trading days):
  * population E(s, T) = stocks eligible at s (point-in-time liquidity, data/processed/
    eligibility.parquet) that have a price on or after day s + H (full-horizon rule);
  * price relatives R_{i,t} = P_{i,s+t} / P_{i,s},  t = 0..H;
  * size 1: every stock in E(s, T) is one path (exact, no sampling);
  * size n > 1: ``n_draws`` random portfolios of n distinct stocks from E(s, T),
    equal-weighted at s, buy-and-hold: W_t = (1/n) Σ_i R_{i,t};
  * ruin_b = 1{ min_{1<=t<=H} W_t <= b } on observed days (barrier.py).
Within a path, a member in a long trading gap is valued at its last observed price
(mark to last trade). Exited stocks (delisted, suspended, merged) are held as cash at
last price x (1 + delta) after their last trade (data/processed/adj_close_wide.parquet
is built that way by data.prowess_source.extend_exited), so they meet the full-horizon
rule instead of dropping out.

Estimators
----------
p_s        = share of paths at start date s that hit b within T
p_hat      = mean of p_s over start dates (each start month weighted equally)
p_pooled   = share over all paths pooled (weights later, larger cross-sections more)
SE (HAC)   = Newey–West standard error of p_hat from the series p_s, Bartlett kernel,
             lag = 12·T months. Paths from adjacent start months overlap by
             (12T−1)/12T, so p_s is strongly autocorrelated. Averaging over stocks within
             s first absorbs cross-sectional correlation (common market shocks).
SE (naive) = sqrt(p(1−p)/n_paths): treats every path as independent. Shown only to
             illustrate how much overlap matters; NOT for inference.
n_indep    = sample span / T: number of non-overlapping T-year windows. 10-year
             estimates rest on about 2 such windows and are imprecise by construction.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .barrier import hits_by_horizon, terminal_below
from .config import Config
from .rng import get_rng

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def newey_west_se(x: np.ndarray, lag: int) -> float:
    """HAC standard error of the mean of x (Bartlett weights 1 - k/(lag+1))."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return np.nan
    e = x - x.mean()
    lag = min(lag, n - 1)
    v = e @ e / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(np.sqrt(max(v, 0.0) / n))


# ---------------------------------------------------------------------------
# path generation
# ---------------------------------------------------------------------------
def _draw_weights(rng: np.random.Generator, n_pop: int, n: int, draws: int) -> np.ndarray:
    """(n_pop x draws) equal-weight matrix; each column picks n distinct stocks."""
    pick = np.argsort(rng.random((draws, n_pop)), axis=1)[:, :n]
    w = np.zeros((n_pop, draws), np.float64)
    w[pick, np.arange(draws)[:, None]] = 1.0 / n
    return w


def _ffill_rows(a: np.ndarray) -> np.ndarray:
    """Forward-fill NaN along axis 0 (time)."""
    idx = np.where(np.isfinite(a), np.arange(a.shape[0])[:, None], 0)
    np.maximum.accumulate(idx, axis=0, out=idx)
    return np.take_along_axis(a, idx, axis=0)


def portfolio_wealth(R: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Buy-and-hold wealth for many portfolios at once.

    R : (H+1, N) price relatives (NaN = unobserved); weights : (N, D), columns sum to 1.
    Returns (H+1, D); NaN where any member with positive weight is unobserved.
    """
    obs = np.isfinite(R)
    W = np.nan_to_num(R) @ weights
    if not obs.all():
        missing = (~obs).astype(np.float64) @ (weights > 0)
        W[missing > 0] = np.nan
    return W


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def run(cfg: Config, prices: pd.DataFrame, elig: pd.DataFrame, sizes=None, n_draws=None):
    r = cfg.ruin
    levels = list(r.barrier_levels)
    horizons_y = list(r.horizons_years)
    H = {T: r.horizon_days(T) for T in horizons_y}
    sizes = list(sizes or cfg.portfolios.sizes)
    n_draws = n_draws or cfg.portfolios.n_draws
    cal = prices.index
    P = prices.to_numpy(float)
    tick = np.array(prices.columns)
    last_obs = np.array([np.max(np.where(np.isfinite(P[:, j]))[0]) for j in range(P.shape[1])])
    col = {t: j for j, t in enumerate(tick)}

    eg = elig[elig["eligible"]]
    by_start = {s: g["ticker"].tolist() for s, g in eg.groupby("start_date")}

    stock_rows, port_rows = [], []
    for s, members in sorted(by_start.items()):
        i0 = cal.get_loc(s)
        feas = [T for T in horizons_y if i0 + H[T] <= len(cal) - 1]
        if not feas:
            continue
        Hmax = H[max(feas)]
        js = np.array([col[t] for t in members if t in col])
        R_all = P[i0: i0 + Hmax + 1, js] / P[i0, js]
        # mark to last trade: inside a long gap (suspension) a member is valued at its
        # last observed price, so one suspended member no longer blanks the whole
        # portfolio's wealth path. For a single stock this leaves the running minimum
        # and the terminal value unchanged.
        R_all = _ffill_rows(R_all)

        for T in feas:
            ok = last_obs[js] >= i0 + H[T]                       # full-horizon rule
            R = R_all[: H[T] + 1, ok]
            names = tick[js][ok]
            if R.shape[1] == 0:
                continue
            # ---- size 1: every stock -------------------------------------
            hit = hits_by_horizon(R, levels, [H[T]])[:, 0]       # (B, N)
            term = terminal_below(R, levels, [H[T]])[:, 0]
            mins = np.fmin.reduce(R[1:], axis=0)
            for k, tk in enumerate(names):
                stock_rows.append((s, T, tk, mins[k], *hit[:, k], *term[:, k]))
            # ---- size n: random portfolios --------------------------------
            for n in sizes:
                if n == 1 or R.shape[1] < n:
                    continue
                rng = get_rng(cfg.seed, "empirical_draws", n, T, str(s.date()))
                Wm = _draw_weights(rng, R.shape[1], n, n_draws)
                W = portfolio_wealth(R, Wm)
                hp = hits_by_horizon(W, levels, [H[T]])[:, 0].mean(axis=1)
                tp = terminal_below(W, levels, [H[T]])[:, 0].mean(axis=1)
                port_rows.append((s, T, n, R.shape[1], n_draws, *hp, *tp))
        log.info("start %s done", s.date())

    bl = [f"{x:.2f}" for x in r.barrier_losses]
    stock = pd.DataFrame(stock_rows, columns=["start_date", "T", "ticker", "min_wealth"]
                         + [f"hit_{b}" for b in bl] + [f"term_{b}" for b in bl])
    port = pd.DataFrame(port_rows, columns=["start_date", "T", "n", "pop_size", "draws"]
                        + [f"hit_{b}" for b in bl] + [f"term_{b}" for b in bl])
    return stock, port


def per_start_shares(stock: pd.DataFrame, port: pd.DataFrame, barrier_losses) -> pd.DataFrame:
    """Long table: start_date, T, n, barrier_loss, p_s (first passage), q_s (terminal), n_paths."""
    rows = []
    for b in barrier_losses:
        key = f"{b:.2f}"
        g = stock.groupby(["start_date", "T"]).agg(p=(f"hit_{key}", "mean"), q=(f"term_{key}", "mean"),
                                                    n_paths=("ticker", "size")).reset_index()
        rows.append(g.assign(n=1, barrier_loss=b))
        if len(port):
            pp = port.assign(p=port[f"hit_{key}"], q=port[f"term_{key}"], n_paths=port["draws"],
                             barrier_loss=b)[["start_date", "T", "n", "p", "q", "n_paths", "barrier_loss"]]
            rows.append(pp)
    return pd.concat(rows, ignore_index=True)


def summarise(shares: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    span_years = (calendar.max() - calendar.min()).days / 365.25
    out = []
    for (b, T, n), g in shares.groupby(["barrier_loss", "T", "n"]):
        g = g.sort_values("start_date")
        p = g["p"].to_numpy()
        tot = g["n_paths"].sum()
        pooled = float((g["p"] * g["n_paths"]).sum() / tot)
        out.append({
            "barrier_loss": b, "T": T, "n": n,
            "p_ruin": p.mean(), "se_hac": newey_west_se(p, 12 * T),
            "se_naive": np.sqrt(p.mean() * (1 - p.mean()) / tot),
            "p_pooled": pooled, "p_terminal": g["q"].mean(),
            "n_start_dates": len(g), "n_paths": int(tot),
            "first_start": g["start_date"].min().date(), "last_start": g["start_date"].max().date(),
            "n_indep_windows": round(span_years / T, 1),
        })
    return pd.DataFrame(out).sort_values(["barrier_loss", "T", "n"]).reset_index(drop=True)
