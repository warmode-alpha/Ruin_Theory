"""Data cleaning with explicit, logged rules.

Nothing is dropped silently. Every stock ends in exactly one bucket:
``included`` or ``excluded:<rule>``, recorded in data/reference/exclusions.csv.

Steps
-----
1. Trading calendar. A date is an NSE trading day if at least
   ``calendar_min_coverage`` of stocks that are "alive" on that date (between
   their first and last price) have a price. This removes stray vendor dates
   while keeping genuine sessions (e.g. Muhurat trading).
2. Per-stock window = first to last valid adjusted close. Within the window the
   series is re-indexed to the calendar.
3. Invalid prices (<= 0) are set to missing and logged.
4. Gaps: runs of missing prices of length <= ``max_ffill_days`` are forward-filled
   (price unchanged ⇒ zero return; volume set to 0; row flagged ``ffilled``).
   Longer gaps are LEFT MISSING and reported in gaps_long.csv — how the
   empirical step treats paths that cross them is a decision for the author.
5. Splits/bonuses: yfinance prices are already split-adjusted. As a check, any
   |daily adjusted return| > ``split_jump_threshold`` is written to
   large_moves.csv with whether the vendor recorded a split that day. These
   rows are flagged for manual review, not altered or dropped.
6. Exclusion rules, evaluated in order (first failing rule is recorded):
   a. no_data                — vendor returned nothing
   b. min_history            — window shorter than ``min_history_years`` × 252 trading days
   c. zero_volume            — share of observed days with zero volume > ``max_zero_volume_share``
   d. low_traded_value       — median daily traded value (close × volume, INR) < threshold
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Config


@dataclass
class CleanResult:
    prices: pd.DataFrame          # long: date, ticker, close, adj_close, volume, ffilled
    adj_close_wide: pd.DataFrame  # date × ticker, included stocks only
    calendar: pd.DatetimeIndex
    stock_report: pd.DataFrame    # one row per stock: stats + status
    large_moves: pd.DataFrame
    long_gaps: pd.DataFrame
    invalid_prices: pd.DataFrame


def build_calendar(raw: pd.DataFrame, min_coverage: float) -> pd.DatetimeIndex:
    valid = raw.dropna(subset=["adj_close"])
    span = valid.groupby("ticker")["date"].agg(["min", "max"])
    dates = pd.DatetimeIndex(sorted(valid["date"].unique()))
    # number of stocks alive on each date (between first and last price)
    starts = np.searchsorted(dates.values, span["min"].values, side="left")
    ends = np.searchsorted(dates.values, span["max"].values, side="right")
    alive = np.zeros(len(dates) + 1, dtype=int)
    np.add.at(alive, starts, 1)
    np.add.at(alive, ends, -1)
    alive = np.cumsum(alive)[:-1]
    have = valid.groupby("date")["ticker"].nunique().reindex(dates).fillna(0).values
    coverage = have / np.maximum(alive, 1)
    return dates[coverage >= min_coverage]


def _gap_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of consecutive True runs."""
    runs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            runs.append((i, j - i))
            i = j
        else:
            i += 1
    return runs


def clean_one(d: pd.DataFrame, calendar: pd.DatetimeIndex, cfg: Config):
    c = cfg.data.cleaning
    d = d.sort_values("date").set_index("date")
    invalid = d[(d["adj_close"] <= 0) | (d["close"] <= 0)]
    d.loc[invalid.index, ["adj_close", "close"]] = np.nan
    valid_idx = d["adj_close"].dropna().index
    if len(valid_idx) == 0:
        return None, invalid, [], pd.DataFrame()
    win = calendar[(calendar >= valid_idx.min()) & (calendar <= valid_idx.max())]
    off_calendar = d.index.difference(calendar)
    s = d.reindex(win)
    miss = s["adj_close"].isna().values
    s["ffilled"] = False
    long_gaps = []
    for start, length in _gap_runs(miss):
        if length <= c.max_ffill_days:
            s.iloc[start:start + length, s.columns.get_loc("ffilled")] = True
        else:
            long_gaps.append((win[start], win[start + length - 1], length))
    fill = s["ffilled"].values
    for col in ["adj_close", "close"]:
        s[col] = s[col].ffill().where(fill | ~s[col].isna())
    s.loc[fill, "volume"] = 0.0
    s["split_ratio"] = s["split_ratio"].fillna(0.0)
    # NB: compute the return column BEFORE filtering. Assigning a Series to an
    # empty filtered frame makes pandas adopt the Series' full index.
    s["ret"] = s["adj_close"].pct_change(fill_method=None)
    big = s.loc[s["ret"].abs() > c.split_jump_threshold, ["close", "adj_close", "split_ratio", "ret"]]
    s = s.drop(columns="ret")
    return s, invalid, long_gaps, big.assign(n_off_calendar=len(off_calendar))


def clean(raw: pd.DataFrame, failed: list[str], universe: pd.DataFrame, cfg: Config) -> CleanResult:
    c = cfg.data.cleaning
    tdy = cfg.ruin.trading_days_per_year
    calendar = build_calendar(raw, c.calendar_min_coverage)
    rows, kept, moves, gaps, invalids = [], [], [], [], []
    by_ticker = {t: g for t, g in raw.groupby("ticker", sort=False)}
    for tkr in universe["ticker"]:
        rec = {"ticker": tkr}
        if tkr in failed or tkr not in by_ticker:
            rec["status"] = "excluded:no_data"
            rows.append(rec)
            continue
        s, inv, lg, big = clean_one(by_ticker[tkr], calendar, cfg)
        if len(inv):
            invalids.append(inv.reset_index().assign(ticker=tkr))
        if s is None:
            rec["status"] = "excluded:no_data"
            rows.append(rec)
            continue
        observed = s["adj_close"].notna() & ~s["ffilled"]
        vol_obs = s.loc[observed, "volume"]
        tv = (s.loc[observed, "close"] * vol_obs)
        rec.update(
            first_date=s.index.min(), last_date=s.index.max(),
            n_days=len(s), history_years=len(s) / tdy,
            n_ffilled=int(s["ffilled"].sum()),
            n_long_gaps=len(lg), days_in_long_gaps=int(sum(x[2] for x in lg)),
            zero_volume_share=float((vol_obs == 0).mean()) if len(vol_obs) else np.nan,
            median_traded_value_inr=float(tv.median()) if len(tv) else np.nan,
            n_large_moves=len(big),
            n_vendor_splits=int((s["split_ratio"] > 0).sum()),
        )
        if rec["history_years"] < c.min_history_years:
            rec["status"] = "excluded:min_history"
        elif rec["zero_volume_share"] > c.max_zero_volume_share:
            rec["status"] = "excluded:zero_volume"
        elif not rec["median_traded_value_inr"] >= c.min_median_traded_value_inr:
            rec["status"] = "excluded:low_traded_value"
        else:
            rec["status"] = "included"
        rows.append(rec)
        for a, b, n in lg:
            gaps.append({"ticker": tkr, "gap_start": a, "gap_end": b, "n_days": n,
                         "status": rec["status"]})
        if len(big):
            moves.append(big.reset_index().rename(columns={"index": "date"}).assign(
                ticker=tkr, status=rec["status"]))
        if rec["status"] == "included":
            kept.append(s.reset_index().rename(columns={"index": "date"}).assign(ticker=tkr))

    report = pd.DataFrame(rows).merge(universe[["ticker", "name", "industry"]], on="ticker", how="left")
    prices = pd.concat(kept, ignore_index=True)[
        ["date", "ticker", "close", "adj_close", "volume", "ffilled"]]
    wide = prices.pivot(index="date", columns="ticker", values="adj_close").reindex(calendar)
    return CleanResult(
        prices=prices, adj_close_wide=wide, calendar=calendar, stock_report=report,
        large_moves=pd.concat(moves, ignore_index=True) if moves else pd.DataFrame(),
        long_gaps=pd.DataFrame(gaps),
        invalid_prices=pd.concat(invalids, ignore_index=True) if invalids else pd.DataFrame(),
    )


def clean_benchmark(raw: pd.DataFrame, calendar: pd.DatetimeIndex, cfg: Config) -> pd.DataFrame:
    s, _, lg, _ = clean_one(raw, calendar, cfg)
    return s[["adj_close", "ffilled"]], lg
