"""Out-of-sample forecast test of ruin models (what a risk modeller would actually run).

At each monthly start date s, every unit is forecast using ONLY its trailing W = 756 trading
days (three years) of daily log returns, and the forecast is compared with the realised
first-passage outcome over (s, s + 252T]. Nothing after s is used: parameters, volatility at
longer return frequencies and bootstrap blocks all come from the trailing window.

Units
  single stocks   every stock eligible at s with the full horizon available (the empirical
                  population) and at least ``min_hist`` finite trailing returns
  portfolios      ``n_ports`` random equal-weight buy-and-hold portfolios of n stocks drawn
                  from those single stocks; trailing returns are those of the daily-rebalanced
                  equal-weight portfolio of the same members (mean of available simple returns)

Forecasters (barrier b, horizon H = 252T days, daily monitoring)
  GBM        trailing mean and SD of daily log returns, closed form with the Broadie-Glasserman-
             Kou daily-monitoring correction
  GBM0       the same with zero drift (a common risk-management convention)
  GBM0_q21   zero drift, volatility measured from overlapping 21-day returns:
             sigma_q^2 = Var(q-day log return) / q, which equals sigma^2 * VR(q). This keeps the
             closed form but lets the volatility reflect multi-day dependence
  GBM0_q63   the same with 63-day returns
  BOOT1      i.i.d. bootstrap of the demeaned trailing returns (exact marginal, no dependence)
  BOOT63     stationary block bootstrap (mean block 63 days) of the demeaned trailing returns
  GBM0_X, GBM0_q21_X   GBM0 and GBM0_q21 estimated on ALL history up to s (expanding window,
             at least W days), i.e. a full-cycle rather than a trailing-3-year estimate
The bootstrap forecasters have zero drift, so they are compared like for like with GBM0.

Evaluation (see ``evaluate``): calibration in the large (mean forecast / realised rate,
averaged over start dates, NW SE on the per-start difference with lag 12T), Brier score, and
the Brier skill score relative to GBM0. Calibration curves by forecast decile for figures.
"""
from __future__ import annotations

import logging
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..empirical import _ffill_rows, newey_west_se, portfolio_wealth
from ..mitigation import auc
from ..models.gbm import BGK_BETA
from ..rng import get_rng

log = logging.getLogger(__name__)
METHODS = ["GBM", "GBM0", "GBM0_q21", "GBM0_q63", "BOOT1", "BOOT63", "GBM0_X", "GBM0_q21_X"]
LABELS = {"GBM": "GBM, trailing drift", "GBM0": "GBM, zero drift",
          "GBM0_q21": "GBM, monthly-return volatility", "GBM0_q63": "GBM, quarterly-return volatility",
          "BOOT1": "i.i.d. bootstrap (L = 1)", "BOOT63": "Block bootstrap (L = 63)",
          "GBM0_X": "GBM, zero drift, all history", "GBM0_q21_X": "GBM, monthly-return volatility, all history"}


# ---------------------------------------------------------------------------
# closed forms (vectorised)
# ---------------------------------------------------------------------------
def gbm_fp(nu, sigma, sigma_shift, b, H):
    """Vectorised daily-monitored GBM first-passage probability.

    ``sigma`` drives the diffusion; ``sigma_shift`` is the daily SD used for the BGK barrier
    shift (the monitoring interval is still one day even when sigma is a multi-day volatility).
    """
    from scipy.stats import norm
    nu, sigma, sigma_shift = (np.asarray(x, float) for x in (nu, sigma, sigma_shift))
    a = np.log(b) - BGK_BETA * sigma_shift
    sH = sigma * np.sqrt(H)
    t1 = norm.cdf((a - nu * H) / sH)
    t2 = np.exp(2 * nu * a / sigma**2 + norm.logcdf((a + nu * H) / sH))
    return np.minimum(1.0, t1 + t2)


def q_sigma(x: np.ndarray, q: int) -> float:
    """sqrt(Var(overlapping q-day sums) / q): daily-equivalent volatility at frequency q."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    s = c[q:] - c[:-q]
    return float(np.sqrt(s.var(ddof=1) / q))


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------
def bootstrap_hits(hist: list[np.ndarray], levels, H: int, mean_block: int, n_paths: int,
                   rng: np.random.Generator, chunk_cols: int = 60_000) -> np.ndarray:
    """P(min cumulative log return <= log b within H days) for each unit, stationary bootstrap.

    hist: list of 1-D arrays of (already demeaned) daily log returns, one per unit.
    Returns (len(levels), n_units).
    """
    loga = np.log(np.asarray(levels, float))
    out = np.zeros((len(levels), len(hist)))
    per = max(1, chunk_cols // n_paths)
    p = 1.0 / mean_block
    for c0 in range(0, len(hist), per):
        units = hist[c0: c0 + per]
        lens = np.array([len(u) for u in units])
        offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
        flat = np.concatenate(units)
        n_col = np.repeat(lens, n_paths)
        off_col = np.repeat(offs, n_paths)
        C = len(n_col)
        pos = (rng.random(C) * n_col).astype(np.int64)
        cum = np.zeros(C)
        runmin = np.zeros(C)
        for _ in range(H):
            cum += flat[off_col + pos]
            np.minimum(runmin, cum, out=runmin)
            new = rng.random(C) < p
            pos = np.where(new, (rng.random(C) * n_col).astype(np.int64), pos + 1)
            pos[pos >= n_col] -= n_col[pos >= n_col]
        m = runmin.reshape(len(units), n_paths)
        for i, a in enumerate(loga):
            out[i, c0: c0 + len(units)] = (m <= a).mean(axis=1)
    return out


# ---------------------------------------------------------------------------
# one start date
# ---------------------------------------------------------------------------
def _forecast_block(hist, levels, H, rng, n_paths, hist_long=None):
    """All forecasters for a list of trailing log-return arrays. Returns dict method -> (B, U)."""
    nu = np.array([h.mean() for h in hist])
    sd = np.array([h.std(ddof=1) for h in hist])
    s21 = np.array([q_sigma(h, 21) for h in hist])
    s63 = np.array([q_sigma(h, 63) for h in hist])
    f = {}
    f["GBM"] = np.stack([gbm_fp(nu, sd, sd, b, H) for b in levels])
    z = np.zeros_like(nu)
    f["GBM0"] = np.stack([gbm_fp(z, sd, sd, b, H) for b in levels])
    f["GBM0_q21"] = np.stack([gbm_fp(z, s21, sd, b, H) for b in levels])
    f["GBM0_q63"] = np.stack([gbm_fp(z, s63, sd, b, H) for b in levels])
    dm = [h - h.mean() for h in hist]
    f["BOOT1"] = bootstrap_hits(dm, levels, H, 1, n_paths, rng)
    f["BOOT63"] = bootstrap_hits(dm, levels, H, 63, n_paths, rng)
    hl = hist_long or hist
    sdl = np.array([h.std(ddof=1) for h in hl])
    s21l = np.array([q_sigma(h, 21) for h in hl])
    f["GBM0_X"] = np.stack([gbm_fp(z, sdl, sdl, b, H) for b in levels])
    f["GBM0_q21_X"] = np.stack([gbm_fp(z, s21l, sdl, b, H) for b in levels])
    vr = (s63 / sd) ** 2
    return f, vr


_G: dict = {}


def one_start(args):
    (s, i0, T, H, js, levels, W, min_hist, sizes, n_ports, n_paths, seed) = args
    P, last_obs, tick = _G["P"], _G["last_obs"], _G["tick"]
    # trailing log returns (W days ending at s), realised forward relatives
    Ph = P[i0 - W: i0 + 1, js]
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.diff(np.log(Ph), axis=0)
    ok_hist = np.isfinite(lr).sum(axis=0) >= min_hist
    ok = ok_hist & (last_obs[js] >= i0 + H)
    if ok.sum() < max(sizes) + 5:
        return []
    js, lr = js[ok], lr[:, ok]
    with np.errstate(divide="ignore", invalid="ignore"):
        lrx = np.diff(np.log(P[: i0 + 1, js]), axis=0)          # all history up to s
    R = _ffill_rows(P[i0: i0 + H + 1, js] / P[i0, js])
    rows = []
    rng = get_rng(seed, "v4_forecast", T, str(pd.Timestamp(s).date()))
    for n in sizes:
        if n == 1:
            hist = [c[np.isfinite(c)] for c in lr.T]
            hist_long = [c[np.isfinite(c)] for c in lrx.T]
            Wf = R
            ids = list(tick[js])
        else:
            pick = np.argsort(rng.random((n_ports, len(js))), axis=1)[:, :n]
            wts = np.zeros((len(js), n_ports))
            wts[pick, np.arange(n_ports)[:, None]] = 1.0 / n
            Wf = portfolio_wealth(R, wts)
            hist, hist_long = [], []
            for src, dst in ((lr, hist), (lrx, hist_long)):
                simple = np.expm1(src)
                for k in range(n_ports):
                    with np.errstate(invalid="ignore"), warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        m = np.nanmean(simple[:, pick[k]], axis=1)
                    dst.append(np.log1p(m[np.isfinite(m)]))
            ids = [f"p{k}" for k in range(n_ports)]
        mins = np.fmin.reduce(Wf[1:], axis=0)
        f, vr = _forecast_block(hist, levels, H, rng, n_paths, hist_long)
        for u, name in enumerate(ids):
            row = {"start_date": s, "T": T, "n": n, "unit": name, "vr63": vr[u], "min_wealth": mins[u]}
            for i, b in enumerate(levels):
                bl = f"{1 - b:.2f}"
                row[f"hit_{bl}"] = bool(mins[u] <= b)
                for mth in METHODS:
                    row[f"{mth}_{bl}"] = f[mth][i, u]
            rows.append(row)
    return rows


def run(cfg, prices: pd.DataFrame, elig: pd.DataFrame, horizons=(1, 3), sizes=(1, 10), n_ports: int = 200,
        n_paths: int = 200, W: int = 756, min_hist: int = 504, workers: int | None = None) -> pd.DataFrame:
    levels = list(cfg.ruin.barrier_levels)
    cal = prices.index
    P = prices.to_numpy(float)
    tick = np.array(prices.columns)
    fin = np.isfinite(P)
    last_obs = np.where(fin.any(axis=0), P.shape[0] - 1 - np.argmax(fin[::-1], axis=0), -1)
    col = {t: j for j, t in enumerate(tick)}
    eg = elig[elig["eligible"]]
    tasks = []
    for s, g in sorted(eg.groupby("start_date")):
        i0 = cal.get_loc(s)
        js = np.array([col[t] for t in g["ticker"] if t in col])
        for T in horizons:
            H = cfg.ruin.horizon_days(T)
            if i0 - W < 0 or i0 + H > len(cal) - 1:
                continue
            tasks.append((s, i0, T, H, js, levels, W, min_hist, sizes, n_ports, n_paths, cfg.seed))
    log.info("%d (start, T) tasks", len(tasks))
    rows = []
    _G.update(P=P, last_obs=last_obs, tick=tick)
    import multiprocessing as mp
    with ProcessPoolExecutor(max_workers=workers or 4, mp_context=mp.get_context("fork")) as ex:
        for k, r in enumerate(ex.map(one_start, tasks, chunksize=1)):
            rows += r
            if k % 20 == 0:
                log.info("forecast task %d/%d", k + 1, len(tasks))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
def evaluate(u: pd.DataFrame, barrier_losses, group_cols=("n", "T"), methods=None) -> pd.DataFrame:
    """Calibration and Brier scores per (group, barrier, method), start dates weighted equally."""
    rows = []
    for key, g in u.groupby(list(group_cols)):
        key = key if isinstance(key, tuple) else (key,)
        T = dict(zip(group_cols, key))["T"]
        for b in barrier_losses:
            bl = f"{b:.2f}"
            y = g[f"hit_{bl}"].astype(float)
            per_y = y.groupby(g["start_date"]).mean()
            br0 = ((g[f"GBM0_{bl}"] - y) ** 2).groupby(g["start_date"]).mean()
            for m in (methods or METHODS):
                f = g[f"{m}_{bl}"]
                per_f = f.groupby(g["start_date"]).mean()
                br = ((f - y) ** 2).groupby(g["start_date"]).mean()
                d = (per_f - per_y).to_numpy()
                aucs = [auc(x[f"{m}_{bl}"].to_numpy(float), x[f"hit_{bl}"].to_numpy())
                        for _, x in g.groupby("start_date") if x[f"hit_{bl}"].nunique() == 2]
                tc = np.corrcoef(per_f, per_y)[0, 1] if per_y.std() > 0 and per_f.std() > 0 else np.nan
                pf, py = per_f.mean(), per_y.mean()
                rows.append({**dict(zip(group_cols, key)), "barrier_loss": b, "method": m,
                             "p_forecast": pf, "p_realised": py,
                             "ratio": pf / py if py > 0 else np.nan,
                             "diff": d.mean(), "diff_se": newey_west_se(d, 12 * T),
                             "brier": br.mean(), "bss_vs_gbm0": 1 - br.mean() / br0.mean() if br0.mean() > 0 else np.nan,
                             "auc_within": np.mean(aucs) if aucs else np.nan, "n_auc_starts": len(aucs),
                             "timing_corr": tc, "n_starts": per_y.size, "n_units": len(g)})
    return pd.DataFrame(rows)


def calibration_curve(u: pd.DataFrame, b: float, method: str, n_bins: int = 10) -> pd.DataFrame:
    """Realised frequency by forecast decile (deciles over all units pooled)."""
    bl = f"{b:.2f}"
    f, y = u[f"{method}_{bl}"], u[f"hit_{bl}"].astype(float)
    q = pd.qcut(f.rank(method="first"), n_bins, labels=False)
    return pd.DataFrame({"bin": q, "f": f, "y": y}).groupby("bin").agg(p_forecast=("f", "mean"), p_realised=("y", "mean"),
                                                                       n=("y", "size")).reset_index()
