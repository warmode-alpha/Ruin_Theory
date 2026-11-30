"""Exit rules re-examined (referee Major 1).

v3 compared the MEDIAN terminal wealth of a 30% trailing stop (proceeds into the Nifty 50
TRI) with the median of buy-and-hold and found the stop ahead. Because the stop fires on
almost every 10-year path, the strategy is close to "own the index from early in the
window", and the median stock trails the index (Bessembinder 2018). The missing benchmark is
buying the index at the start date. This module compares, on the same paths:

  hold          buy the stock at the close of s, hold to s+H (delisting value if it exits)
  index_start   buy the Nifty 50 TRI at s instead (no stock at all)
  stop rules    fixed L (exit when W_t <= L) and trailing d (exit when W_t <= (1-d) max W)

Execution realism (all optional, all on by default in the v4 run):
  next_open   the stop is observed at the close of day t; the sale is a market order at the
              OPEN of the next day with a trade (fill = A_u x open_u / close_u). v3 sold at the
              triggering close, which is not achievable.
  locks       a day on which the stock is locked at its lower circuit (one price all day,
              down) cannot be used to sell; the order waits for the first unlocked day.
  cash        proceeds held in cash earn the 3-month money-market rate (FRED/OECD India
              3-month interbank rate from Nov-2011; before that a constant equal to its
              2011-11..2026-09 mean, see data/reference/india_3m_interbank_fred.csv), or
              are reinvested in the Nifty 50 TRI.
  costs       one-way cost c (default 0.20%: STT 0.1% on delivery sales, brokerage, exchange
              and stamp charges) on the sale and again on the index purchase.
  tax         capital-gains tax at sale on a positive gain only (no loss offset): short-term
              (held < 1 year) 15%, long-term 10% (pre-July-2024 rates; 20% / 12.5% after
              2024-07-23). Holders who never sell pay nothing within the horizon, so the tax
              variant is the most favourable possible case for buy-and-hold.

Reported per strategy, averaged over start dates (each start month weighted equally):
  mean, median, p10, p25, p75, p90 of terminal wealth W_T
  CE_g  certainty-equivalent wealth under CRRA utility, g in {2, 5}:
        CE = (mean W^(1-g))^(1/(1-g)); W floored at 0.01 so a total loss is finite but harsh
  P(W_T < 0.5), P(ruin90) = P(min wealth <= 0.1)
  differences vs index_start with Newey-West SEs (lag 12T)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..empirical import newey_west_se

FLOOR = 0.01


def daily_cash_index(calendar: pd.DatetimeIndex, rate_csv, use_tbill: bool = True) -> pd.Series:
    """Cash index. Before the FRED series starts (Nov 2011) the RBI 91-day T-bill monthly mean is
    used when data/external/india_tbill_91d.csv exists (ruin.data.external); otherwise a constant
    equal to the 2011-11..2026-09 mean."""
    from ..data.external import load, monthly_cash_rate
    fred = pd.read_csv(rate_csv, parse_dates=["date"]).set_index("date")["rate_pct"] / 100
    fill = float(fred.loc["2011-11-01":"2026-09-01"].mean())
    tb = load("tbill")[0] if use_tbill else None
    r = monthly_cash_rate(rate_csv, tb) / 100
    m = r.reindex(pd.date_range("2005-01-01", calendar.max() + pd.offsets.MonthBegin(1), freq="MS"))
    m.loc[: r.index.min() - pd.Timedelta(days=1)] = fill
    m = m.ffill()
    daily = m.reindex(calendar, method="ffill")
    gap = np.diff(calendar.values).astype("timedelta64[D]").astype(float)
    g = np.concatenate([[1.0], (1 + daily.to_numpy()[:-1]) ** (gap / 365.0)])
    return pd.Series(np.cumprod(g), index=calendar, name="cash")


def _tax_rate(sale_date: pd.Timestamp, held_days: np.ndarray) -> np.ndarray:
    new = sale_date >= pd.Timestamp("2024-07-23")
    st, lt = (0.20, 0.125) if new else (0.15, 0.10)
    return np.where(held_days < 365, st, lt)


def exit_study(cfg: Config, prices: pd.DataFrame, paths: pd.DataFrame, nifty: pd.Series, cash: pd.Series,
               open_frac: pd.DataFrame | None, locked: pd.DataFrame | None,
               horizons=(1, 3, 5, 10), rules=(("fixed", 0.7), ("fixed", 0.5), ("trailing", 0.7), ("trailing", 0.5)),
               reinvest: str = "nifty", cost: float = 0.002, tax: bool = False, next_open: bool = True):
    cal = prices.index
    P = prices.to_numpy(float)
    I = nifty.reindex(cal).ffill().to_numpy(float)
    C = cash.reindex(cal).to_numpy(float)
    OF = open_frac.to_numpy(float) if open_frac is not None else None
    LK = locked.to_numpy(bool) if locked is not None else None
    col = {t: j for j, t in enumerate(prices.columns)}
    rows = []
    for T in horizons:
        H = cfg.ruin.horizon_days(T)
        for s, g in paths[paths["T"] == T].groupby("start_date"):
            i0 = cal.get_loc(s)
            if not np.isfinite(I[i0:i0 + H + 1]).all():
                continue
            js = np.array([col[t] for t in g["ticker"]])
            W = P[i0:i0 + H + 1, js] / P[i0, js]
            Wf = pd.DataFrame(W).ffill().to_numpy()
            term = Wf[-1]
            mn = np.fmin.reduce(W[1:], axis=0)
            idx_path = I[i0:i0 + H + 1] / I[i0]
            base = {"start_date": s, "T": T, "n_paths": W.shape[1]}
            rows.append({**base, **_metrics(term, mn), "strategy": "hold"})
            rows.append({**base, **_metrics(np.full(W.shape[1], idx_path[-1]),
                                            np.full(W.shape[1], idx_path[1:].min())), "strategy": "index_start"})
            seg_I, seg_C = I[i0:i0 + H + 1], C[i0:i0 + H + 1]
            for kind, lvl in rules:
                w = Wf[1:]
                if kind == "fixed":
                    hit = w <= lvl
                else:
                    hit = w <= lvl * np.fmax.accumulate(Wf, axis=0)[1:]
                hit &= np.isfinite(W[1:])
                trig = hit.any(axis=0)
                k = np.where(trig, np.argmax(hit, axis=0) + 1, -1)
                fill_k = k.copy()
                fill_w = np.where(trig, Wf[np.clip(k, 0, H), np.arange(W.shape[1])], np.nan)
                if next_open and OF is not None:
                    for p in np.where(trig)[0]:
                        j = js[p]
                        u = k[p] + 1
                        while u <= H:
                            ofv = OF[i0 + u, j]
                            if np.isfinite(ofv) and np.isfinite(P[i0 + u, j]) and not (LK is not None and LK[i0 + u, j]):
                                break
                            u += 1
                        if u > H:            # could not sell before the horizon: rides to the end
                            trig[p] = False
                            continue
                        fill_k[p] = u
                        fill_w[p] = P[i0 + u, j] / P[i0, j] * OF[i0 + u, j]
                proceeds = fill_w * (1 - cost)
                if tax:
                    held = (cal[i0 + np.clip(fill_k, 0, H)] - cal[i0]).days.to_numpy()
                    gain = np.clip(proceeds - 1.0, 0, None)
                    rate = np.array([_tax_rate(cal[i0 + max(fk, 0)], np.array([h]))[0] for fk, h in zip(fill_k, held)])
                    proceeds = proceeds - rate * gain
                kk = np.clip(fill_k, 0, H)
                if reinvest == "nifty":
                    after_end = seg_I[-1] / seg_I[kk] * (1 - cost)
                    runmin = np.minimum.accumulate(seg_I[::-1])[::-1]
                    after_min = runmin[kk] / seg_I[kk] * (1 - cost)
                else:
                    after_end = seg_C[-1] / seg_C[kk]
                    after_min = np.ones_like(after_end)
                st_term = np.where(trig, proceeds * after_end, term)
                pre_min = np.array([np.nanmin(W[1:kk[p] + 1, p]) if trig[p] else mn[p] for p in range(W.shape[1])])
                st_min = np.where(trig, np.minimum(pre_min, proceeds * after_min), mn)
                rows.append({**base, **_metrics(st_term, st_min), "strategy": f"{kind}_{int(round((1 - lvl) * 100))}",
                             "trigger_rate": trig.mean(),
                             "median_fill_vs_trigger": np.nanmedian(fill_w[trig] / Wf[np.clip(k, 0, H), np.arange(W.shape[1])][trig]) if trig.any() else np.nan,
                             "share_delayed": np.mean(fill_k[trig] > k[trig] + 1) if trig.any() else np.nan})
    ps = pd.DataFrame(rows)
    return _aggregate(ps), ps


def _metrics(term: np.ndarray, mn: np.ndarray) -> dict:
    t = np.asarray(term, float)
    tf = np.maximum(t, FLOOR)
    q = np.quantile(t, [0.10, 0.25, 0.5, 0.75, 0.90])
    return {"mean": t.mean(), "p10": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p90": q[4],
            "ce2": 1 / np.mean(1 / tf), "ce5": np.mean(tf ** -4) ** (-1 / 4),
            "p_term_lt_half": (t < 0.5).mean(), "ruin90": (np.asarray(mn) <= 0.1).mean()}


def _aggregate(ps: pd.DataFrame) -> pd.DataFrame:
    vals = ["mean", "p10", "p25", "median", "p75", "p90", "ce2", "ce5", "p_term_lt_half", "ruin90",
            "trigger_rate", "median_fill_vs_trigger", "share_delayed"]
    out = []
    for (T, strat), g in ps.groupby(["T", "strategy"]):
        g = g.set_index("start_date")
        ref = ps[(ps["T"] == T) & (ps["strategy"] == "index_start")].set_index("start_date")
        hold = ps[(ps["T"] == T) & (ps["strategy"] == "hold")].set_index("start_date")
        r = {"T": T, "strategy": strat, "n_starts": len(g)}
        for c in vals:
            if c in g and g[c].notna().any():
                r[c] = g[c].mean()
        for c in ["mean", "median", "ce2", "ce5"]:
            for nm, base in [("index", ref), ("hold", hold)]:
                d = (g[c] - base.loc[g.index, c]).to_numpy()
                r[f"d_{c}_vs_{nm}"] = d.mean()
                r[f"d_{c}_vs_{nm}_se"] = newey_west_se(d, 12 * T)
        out.append(r)
    return pd.DataFrame(out)
