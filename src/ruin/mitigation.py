"""Phase 7: can ruin be anticipated (Test 1) or limited by exit rules (Test 2)?

Test 1 - out-of-sample indicators
---------------------------------
At each monthly start date s and for each stock eligible at s (the Phase 3
population), indicators are computed ONLY from the trailing ``window`` trading
days ending at s (inclusive of the close on s, when the investor buys):
  SD        annualised SD of daily log returns
  Beta      cov(r_i, r_Nifty50)/var(r_Nifty50) (NaN before Sep-2007 / < 200 joint obs)
  VaR95     -5th percentile of daily simple returns
  CVaR95    -mean of daily simple returns at or below that percentile
  MaxDD     maximum drawdown of the price within the window
  CurDD     current drawdown: 1 - P_s / max(P over window)
  NegMom    minus the 12-month price return (a priori: past losers riskier)
  GBM_P     GBM first-passage probability (daily-monitoring corrected) for the same
            barrier and horizon, from trailing nu and sigma
All are oriented so that HIGHER = predicted riskier.
The outcome is the empirical ruin indicator over (s, s+T] from Phase 3, so the
indicator never sees the outcome window.
Scores:
  AUC_s     Mann-Whitney AUC within start date s = P(indicator of a ruined stock >
            indicator of a non-ruined stock); 0.5 = no skill. Averaged over start dates
            (only dates with both classes), Newey-West SE with lag 12T months.
  Quintiles P(ruin) by within-date indicator quintile, averaged over start dates;
            Q5 - Q1 difference with Newey-West SE.

Test 2 - exit rules (single stocks)
-----------------------------------
For each path (s, stock) with horizon T: wealth W_t = P_{s+t}/P_s on observed days.
  fixed stop L    exit at the first close with W_t <= L
  trailing stop d exit at the first close with W_t <= (1-d) * max_{u<=t} W_u
Exit is at that day's actual close (gaps through the stop are realised) into cash
earning 0% (conservative: ignores interest, which would favour exiting).
Compared with buy-and-hold on:
  P(ruin 90%) (wealth ever <= 0.1), P(terminal < 0.5), median terminal wealth,
  and, among triggered paths, regret = P(held stock ends above the exit price) and
  P(held stock ends above the purchase price).
Survivorship caveat: failed firms are missing, so 'hold' recoveries are overstated
and the benefit of exiting is UNDERSTATED.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .empirical import newey_west_se
from .models import gbm

INDICATORS = ["SD", "Beta", "BetaDimson", "VaR95", "CVaR95", "MaxDD", "CurDD", "NegMom", "GBM_P"]


# ---------------------------------------------------------------------------
# Test 1
# ---------------------------------------------------------------------------
def trailing_indicators(P: np.ndarray, B: np.ndarray, i0: int, window: int, min_obs: int = 200) -> dict:
    """Indicators for each column of price matrix P using rows (i0-window, i0] only.

    P: (days, stocks) adjusted prices with NaN on unobserved days; B: benchmark prices.
    Returns dict name -> array(stocks). Rows after i0 are never touched.
    """
    lo = i0 - window
    seg = P[lo:i0 + 1]
    lr = np.diff(np.log(seg), axis=0)                  # returns ending on days lo+1..i0
    n_obs = np.isfinite(lr).sum(axis=0)
    ok = n_obs >= min_obs
    out = {}
    with np.errstate(all="ignore"):
        out["SD"] = np.nanstd(lr, axis=0, ddof=1) * np.sqrt(252)
        sr = np.expm1(lr)
        q = np.nanquantile(sr, 0.05, axis=0)
        out["VaR95"] = -q
        out["CVaR95"] = -np.array([np.nanmean(sr[:, j][sr[:, j] <= q[j]]) if ok[j] else np.nan
                                   for j in range(sr.shape[1])])
        runmax = np.fmax.accumulate(seg, axis=0)
        out["MaxDD"] = 1 - np.nanmin(seg / runmax, axis=0)
        out["CurDD"] = 1 - seg[-1] / np.nanmax(seg, axis=0)
        first = seg[0]
        out["NegMom"] = -(seg[-1] / first - 1)
        bseg = np.diff(np.log(B[lo:i0 + 1]))
        beta = np.full(P.shape[1], np.nan)
        for j in range(P.shape[1]):
            m = np.isfinite(lr[:, j]) & np.isfinite(bseg)
            if m.sum() >= min_obs:
                beta[j] = np.cov(lr[m, j], bseg[m])[0, 1] / np.var(bseg[m], ddof=1)
        out["Beta"] = beta
        # v4: Dimson (1979) beta, slopes on market returns at lags -1, 0, +1 summed; robust to
        # the thin trading that biases daily OLS beta toward zero for small caps
        bd = np.full(P.shape[1], np.nan)
        Xm = np.column_stack([np.r_[np.nan, bseg[:-1]], bseg, np.r_[bseg[1:], np.nan]])
        for j in range(P.shape[1]):
            m = np.isfinite(lr[:, j]) & np.isfinite(Xm).all(axis=1)
            if m.sum() >= min_obs:
                A = np.column_stack([np.ones(m.sum()), Xm[m]])
                bd[j] = np.linalg.lstsq(A, lr[m, j], rcond=None)[0][1:].sum()
        out["BetaDimson"] = bd
        out["_nu"] = np.nanmean(lr, axis=0)
        out["_sigma"] = np.nanstd(lr, axis=0, ddof=1)
    for k in list(out):
        out[k] = np.where(ok, out[k], np.nan)
    return out


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks for ties; NaN if one class is empty."""
    m = np.isfinite(score)
    s, y = score[m], y[m].astype(bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank(method="average").to_numpy()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def indicator_panel(cfg: Config, prices: pd.DataFrame, bench: pd.Series, paths: pd.DataFrame,
                    window: int = 252) -> pd.DataFrame:
    """Long panel: start_date, T, ticker, indicators..., hit_* outcomes."""
    cal = prices.index
    P = prices.to_numpy(float)
    B = bench.reindex(cal).to_numpy(float)
    col = {t: j for j, t in enumerate(prices.columns)}
    rows = []
    for s, g in paths.groupby("start_date"):
        i0 = cal.get_loc(s)
        if i0 - window < 0:
            continue
        tick = g["ticker"].unique()
        js = np.array([col[t] for t in tick])
        ind = trailing_indicators(P[:, js], B, i0, window)
        d = pd.DataFrame({k: v for k, v in ind.items()}, index=tick)
        d.index.name = "ticker"
        part = g.merge(d.reset_index(), on="ticker", how="left")
        rows.append(part)
    panel = pd.concat(rows, ignore_index=True)
    from scipy.stats import norm
    nu, sg = panel["_nu"].to_numpy(float), panel["_sigma"].to_numpy(float)
    H = panel["T"].to_numpy(float) * cfg.ruin.trading_days_per_year
    for b in cfg.ruin.barrier_losses:          # trailing-parameter GBM probability (vectorised gbm.first_passage_prob)
        with np.errstate(all="ignore"):
            a = np.log(1 - b) - gbm.BGK_BETA * sg
            sH = sg * np.sqrt(H)
            p = norm.cdf((a - nu * H) / sH) + np.exp(2 * nu * a / sg**2 + norm.logcdf((a + nu * H) / sH))
        panel[f"GBM_P_{b:.2f}"] = np.where(np.isfinite(p), np.minimum(p, 1.0), np.nan)
    return panel


def score_indicators(panel: pd.DataFrame, barrier_losses) -> tuple[pd.DataFrame, pd.DataFrame]:
    auc_rows, q_rows = [], []
    for b in barrier_losses:
        y = f"hit_{b:.2f}"
        for T, gT in panel.groupby("T"):
            for ind in INDICATORS:
                col = f"GBM_P_{b:.2f}" if ind == "GBM_P" else ind
                per_s, qs = [], []
                for s, g in gT.groupby("start_date"):
                    a = auc(g[col].to_numpy(float), g[y].to_numpy())
                    if np.isfinite(a):
                        per_s.append((s, a))
                    x = g[[col, y]].dropna()
                    if len(x) >= 25 and x[col].nunique() >= 5:
                        qq = pd.qcut(x[col].rank(method="first"), 5, labels=False)
                        qs.append(x.groupby(qq)[y].mean().reindex(range(5)).to_numpy())
                if per_s:
                    a = np.array([v for _, v in per_s])
                    auc_rows.append({"barrier_loss": b, "T": T, "indicator": ind, "AUC": a.mean(),
                                     "AUC_se": newey_west_se(a, 12 * T), "n_starts": len(a)})
                if qs:
                    Q = np.vstack(qs)
                    diff = Q[:, 4] - Q[:, 0]
                    q_rows.append({"barrier_loss": b, "T": T, "indicator": ind,
                                   **{f"Q{k + 1}": Q[:, k].mean() for k in range(5)},
                                   "Q5_minus_Q1": diff.mean(), "Q5_minus_Q1_se": newey_west_se(diff, 12 * T),
                                   "n_starts": len(Q)})
    return pd.DataFrame(auc_rows), pd.DataFrame(q_rows)


# ---------------------------------------------------------------------------
# Test 2
# ---------------------------------------------------------------------------
def apply_exit_rule(W: np.ndarray, kind: str, level: float) -> tuple[np.ndarray, np.ndarray]:
    """W: (H+1, paths) wealth, W[0]=1, NaN = unobserved. Returns (triggered, exit_index).

    fixed:    first t>=1 with W_t <= level           (level = 1 - loss, e.g. 0.5)
    trailing: first t>=1 with W_t <= level * running max of W up to t  (level = 1 - drawdown)
    """
    w = W[1:]
    if kind == "fixed":
        hit = w <= level
    elif kind == "trailing":
        rm = np.fmax.accumulate(W, axis=0)[1:]
        hit = w <= level * rm
    else:
        raise ValueError(kind)
    trig = hit.any(axis=0)
    idx = np.where(trig, np.argmax(hit, axis=0) + 1, -1)
    return trig, idx


def _last_obs(W: np.ndarray) -> np.ndarray:
    idx = np.where(np.isfinite(W), np.arange(W.shape[0])[:, None], -1).max(axis=0)
    return W[idx, np.arange(W.shape[1])]


def exit_rule_study(cfg: Config, prices: pd.DataFrame, paths: pd.DataFrame, horizons=(5, 10),
                    rules=(("fixed", 0.7), ("fixed", 0.5), ("trailing", 0.7), ("trailing", 0.5)),
                    reinvest: pd.Series | None = None):
    """Exit-rule study. ``reinvest``: index levels on the trading calendar. If given, exit
    proceeds are reinvested in that index until the horizon end (otherwise held as cash at 0%),
    and only start dates for which the index is available over the whole window are used.
    Ruin after reinvestment (the index itself falling) is counted.
    """
    cal = prices.index
    I = None
    if reinvest is not None:
        I = reinvest.reindex(cal).ffill().to_numpy(float)
    P = prices.to_numpy(float)
    col = {t: j for j, t in enumerate(prices.columns)}
    per_start = []
    for T in horizons:
        H = cfg.ruin.horizon_days(T)
        for s, g in paths[paths["T"] == T].groupby("start_date"):
            i0 = cal.get_loc(s)
            if I is not None and not np.isfinite(I[i0:i0 + H + 1]).all():
                continue                      # index not available over the whole window
            js = np.array([col[t] for t in g["ticker"]])
            W = P[i0:i0 + H + 1, js] / P[i0, js]
            term = _last_obs(W)
            mn = np.fmin.reduce(W[1:], axis=0)
            base = {"start_date": s, "T": T, "n_paths": W.shape[1]}
            hold = {"ruin90": (mn <= 0.1).mean(), "term_lt_half": (term < 0.5).mean(),
                    "median_term": np.median(term), "mean_term": term.mean()}
            per_start.append({**base, "strategy": "hold", **hold})
            for kind, lvl in rules:
                trig, idx = apply_exit_rule(W, kind, lvl)
                exit_w = np.where(trig, W[np.clip(idx, 0, None), np.arange(W.shape[1])], np.nan)
                if I is None:
                    after_end = np.ones(W.shape[1])
                    after_min = np.ones(W.shape[1])
                else:                          # reinvest in the index from the exit day to s+H
                    seg = I[i0:i0 + H + 1]
                    runmin_rev = np.minimum.accumulate(seg[::-1])[::-1]      # min over [t, H]
                    k = np.clip(idx, 0, None)
                    after_end = np.where(trig, seg[-1] / seg[k], 1.0)
                    after_min = np.where(trig, runmin_rev[k] / seg[k], 1.0)
                strat_term = np.where(trig, exit_w * after_end, term)
                # ruin under the strategy: path up to exit, then the reinvested index path
                ruin = np.where(trig, exit_w * after_min <= 0.1, mn <= 0.1)
                # after-trigger behaviour of the held stock
                later90 = np.array([np.nanmin(W[i:, k]) <= 0.1 if t else False
                                    for k, (t, i) in enumerate(zip(trig, idx))])
                ntr = trig.sum()
                per_start.append({**base, "strategy": f"{kind}_{int(round((1 - lvl) * 100))}",
                                  "ruin90": ruin.mean(), "term_lt_half": (strat_term < 0.5).mean(),
                                  "median_term": np.median(strat_term), "mean_term": strat_term.mean(),
                                  "trigger_rate": trig.mean(),
                                  "p_later90_given_trig": later90[trig].mean() if ntr else np.nan,
                                  "regret_above_exit": (term[trig] > exit_w[trig]).mean() if ntr else np.nan,
                                  "recover_above_start": (term[trig] >= 1).mean() if ntr else np.nan,
                                  "median_exit_wealth": np.median(exit_w[trig]) if ntr else np.nan,
                                  "median_hold_term_if_trig": np.median(term[trig]) if ntr else np.nan,
                                  "hold_beats_exit_if_trig": (term[trig] > strat_term[trig]).mean() if ntr else np.nan})
    ps = pd.DataFrame(per_start)
    rows = []
    for (T, strat), g in ps.groupby(["T", "strategy"]):
        h = ps[(ps["T"] == T) & (ps["strategy"] == "hold")].set_index("start_date")
        g = g.set_index("start_date")
        r = {"T": T, "strategy": strat, "n_starts": len(g)}
        for c in ["ruin90", "term_lt_half", "median_term", "mean_term", "trigger_rate", "p_later90_given_trig",
                  "regret_above_exit", "recover_above_start", "median_exit_wealth", "median_hold_term_if_trig",
                  "hold_beats_exit_if_trig"]:
            if c in g:
                r[c] = g[c].mean()
        for c in ["ruin90", "term_lt_half", "median_term"]:
            d = (g[c] - h.loc[g.index, c]).to_numpy()
            r[f"d_{c}_vs_hold"] = d.mean()
            r[f"d_{c}_vs_hold_se"] = newey_west_se(d, 12 * T)
        rows.append(r)
    return pd.DataFrame(rows), ps
