"""Corporate-action and vendor-error corrections to adjusted prices.

All corrections act on ``adj_close`` only. ``close`` and ``volume`` are left as
reported: vendor split errors usually hit both by inverse factors, so their
product, traded value, is still right and the liquidity rules stay unaffected.

Manual corrections (data/reference/corporate_actions_manual.csv)
----------------------------------------------------------------
Each row is one verified event. ``factor`` multiplies prices.
  scale_before   adj[d < date] *= factor
                 * missing split/bonus adjustment of k:1  -> factor = 1/k
                 * split adjusted twice by the vendor      -> factor = k
  scale_window   adj[date <= d < end_date] *= factor  (window on the wrong scale)
  truncate_before  drop rows with d < date (data before is not this company or unreliable)
  demerger       adj[d < date] *= adj[date] / adj[prev day], so the ex-date return is 0.
                 We have no market value for the spun-off shares on the ex-date.
                 Assuming the holder's total wealth is unchanged that day removes
                 the spurious "loss" and costs only one day's true return.
  keep_genuine   no change; documents that a large move was checked and is real

Automatic vendor-error rules (applied per stock in clean.py)
------------------------------------------------------------
  stale block    >= ``stale_min_days`` consecutive days with zero volume AND an
                 unchanged price: the vendor stopped updating, so these days are
                 set to missing. A stale block at the start of a stock's history is
                 dropped, so the history starts at the first live price.
  one-day spike  |r_t| > ``spike_threshold`` and P_{t+1}/P_{t-1} in [0.8, 1.25]:
                 one bad print that fully reverses, set to missing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ACTIONS = {"scale_before", "scale_window", "truncate_before", "demerger", "keep_genuine"}


def load_manual(path) -> pd.DataFrame:
    t = pd.read_csv(path, parse_dates=["date", "end_date"])
    bad = set(t["action"]) - ACTIONS
    if bad:
        raise ValueError(f"unknown actions: {bad}")
    return t


def apply_manual(raw: pd.DataFrame, table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply manual corrections. Returns (corrected raw, log of applied actions)."""
    raw = raw.sort_values(["ticker", "date"]).copy()
    log = []
    for ev in table.itertuples():
        m = raw["ticker"] == ev.ticker
        if not m.any():
            log.append({"ticker": ev.ticker, "date": ev.date, "action": ev.action,
                        "applied": False, "detail": "ticker not in data"})
            continue
        detail = ""
        if ev.action == "scale_before":
            sel = m & (raw["date"] < ev.date)
            raw.loc[sel, "adj_close"] *= ev.factor
            detail = f"{int(sel.sum())} rows x{ev.factor}"
        elif ev.action == "scale_window":
            sel = m & (raw["date"] >= ev.date) & (raw["date"] < ev.end_date)
            raw.loc[sel, "adj_close"] *= ev.factor
            detail = f"{int(sel.sum())} rows x{ev.factor}"
        elif ev.action == "truncate_before":
            sel = m & (raw["date"] < ev.date)
            detail = f"dropped {int(sel.sum())} rows"
            raw = raw[~sel]
        elif ev.action == "demerger":
            s = raw.loc[m].set_index("date")["adj_close"].dropna()
            if ev.date not in s.index:
                raise ValueError(f"{ev.ticker}: demerger date {ev.date.date()} not a price date")
            i = s.index.get_loc(ev.date)
            f = s.iloc[i] / s.iloc[i - 1]
            sel = m & (raw["date"] < ev.date)
            raw.loc[sel, "adj_close"] *= f
            detail = f"{int(sel.sum())} rows x{f:.4f} (ex-day return {f - 1:+.2%} set to 0)"
        log.append({"ticker": ev.ticker, "date": ev.date, "action": ev.action,
                    "applied": True, "detail": detail or "no change"})
    return raw, pd.DataFrame(log)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def stale_mask(adj: pd.Series, vol: pd.Series, min_days: int) -> np.ndarray:
    """True on days inside a stale block (zero volume + unchanged price, >= min_days).

    The first day of a run (where the price was last set) counts as live; the
    repeats after it are stale.
    """
    same = (adj.diff() == 0) & (vol == 0)
    mask = np.zeros(len(adj), bool)
    for a, b in _runs(same.values):
        if b - a >= min_days:  # count repeated (zero-volume, unchanged) days only
            mask[a:b] = True
    return mask


def spike_mask(adj: pd.Series, threshold: float) -> np.ndarray:
    """True on single-day prints that jump > threshold and fully reverse next day."""
    p = adj.values
    mask = np.zeros(len(p), bool)
    for t in range(1, len(p) - 1):
        if not (np.isfinite(p[t - 1]) and np.isfinite(p[t]) and np.isfinite(p[t + 1])):
            continue
        r = p[t] / p[t - 1] - 1
        if abs(r) > threshold and 0.8 <= p[t + 1] / p[t - 1] <= 1.25:
            mask[t] = True
    return mask
