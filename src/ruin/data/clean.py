"""Data cleaning with explicit, logged rules.

Nothing is dropped silently. Every stock ends in one status, ``included`` or
``excluded:<rule>``, recorded in data/reference/stock_report.csv. Every changed
price is counted in that report and logged in a reference CSV.

Pipeline (in this order)
------------------------
0. Sample start: rows before ``data.sample_start`` are dropped (vendor data before
   Aug-2005 has widespread scaling errors).
1. Manual corporate-action corrections (corrections.apply_manual).
2. Per stock, on the vendor's own dates:
   a. invalid prices (<= 0) -> missing
   b. stale blocks (>= stale_min_days, zero volume and unchanged price) -> missing;
      a leading stale block moves the stock's start to the first live price
   c. one-day reversing spikes -> missing (run on trading-calendar dates only)
   d. gap-jump truncation: if the first observed move after a long gap
      (> max_ffill_days) exceeds review_move_threshold, history before the gap is
      dropped. The pre-gap level is typically a frozen, mis-scaled vendor price and
      the true move across the outage cannot be verified. Moves listed as
      keep_genuine in the manual table are exempt. Switched off for Prowess
      (``cleaning.gap_jump_truncate: false``): Prowess stores no rows on no-trade
      days, so there are no frozen pre-gap prices, and a large move after a
      suspension is usually a genuine collapse that must stay in the sample.
3. Trading calendar: a date is an NSE trading day if at least
   ``calendar_min_coverage`` of stocks alive on that date have a price.
4. Re-index each stock to the calendar between its first and last live price.
   Gaps of <= ``max_ffill_days`` are forward-filled (zero return, flagged
   ``ffilled``). Longer gaps stay missing and go to gaps_long.csv; ruin is then
   checked only on observed days (config ``long_gap_policy``).
5. Remaining |daily move| > ``review_move_threshold`` between consecutive observed
   prices -> large_moves.csv for review (not altered).
6. Volume semantics:
      volume > 0                          -> traded; traded value = close x volume
      volume == 0 and price unchanged     -> genuine no-trade day
      volume == 0 and price changed       -> volume MISSING (the vendor has the
                                             price but not the volume)
7. Static exclusions:
      no_data      vendor returned nothing
      min_history  fewer than min_history_years x 252 observed prices
   Liquidity is NOT a static rule. It is evaluated point-in-time at each start
   date in eligibility.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Config
from .corrections import apply_manual, load_manual, spike_mask, stale_mask


@dataclass
class CleanResult:
    prices: pd.DataFrame          # long: date, ticker, close, adj_close, volume, ffilled, vol_status
    adj_close_wide: pd.DataFrame  # date x ticker, included stocks only (NaN = unobserved)
    calendar: pd.DatetimeIndex
    stock_report: pd.DataFrame
    large_moves: pd.DataFrame
    long_gaps: pd.DataFrame
    vendor_fixes: pd.DataFrame    # rows set to missing by automatic rules
    manual_log: pd.DataFrame


def build_calendar(raw: pd.DataFrame, min_coverage: float) -> pd.DatetimeIndex:
    valid = raw.dropna(subset=["adj_close"])
    span = valid.groupby("ticker")["date"].agg(["min", "max"])
    dates = pd.DatetimeIndex(sorted(valid["date"].unique()))
    starts = np.searchsorted(dates.values, span["min"].values, side="left")
    ends = np.searchsorted(dates.values, span["max"].values, side="right")
    alive = np.zeros(len(dates) + 1, dtype=int)
    np.add.at(alive, starts, 1)
    np.add.at(alive, ends, -1)
    alive = np.cumsum(alive)[:-1]
    have = valid.groupby("date")["ticker"].nunique().reindex(dates).fillna(0).values
    return dates[have / np.maximum(alive, 1) >= min_coverage]


def _gap_runs(mask: np.ndarray) -> list[tuple[int, int]]:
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


def vendor_fix(d: pd.DataFrame, cfg: Config,
               calendar: pd.DatetimeIndex | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Steps 2a–2c on one stock's vendor rows. Returns (fixed rows, log of fixes).

    If ``calendar`` is given, rows on non-trading (stray vendor) dates are dropped
    before spike detection, so a stray row cannot hide a spike's reversal.
    """
    c = cfg.data.cleaning
    d = d.sort_values("date").reset_index(drop=True).copy()
    log = []
    inv = (d["adj_close"] <= 0) | (d["close"] <= 0)
    for i in np.where(inv)[0]:
        log.append((d.at[i, "date"], "invalid_price"))
    d.loc[inv, ["adj_close", "close"]] = np.nan
    d = d.dropna(subset=["adj_close"]).reset_index(drop=True)

    st = stale_mask(d["adj_close"], d["volume"], c.stale_min_days)
    for i in np.where(st)[0]:
        log.append((d.at[i, "date"], "stale"))
    d.loc[st, ["adj_close", "close"]] = np.nan
    # leading stale block: the price before it is the first row; drop it too,
    # since the vendor was not updating from the start
    if len(st) > 1 and st[1] and not st[0]:
        log.append((d.at[0, "date"], "stale_leading"))
        d.loc[0, ["adj_close", "close"]] = np.nan

    if calendar is not None:
        d = d[d["date"].isin(calendar)].reset_index(drop=True)
    obs = d.dropna(subset=["adj_close"])
    sp = spike_mask(obs["adj_close"].reset_index(drop=True), c.spike_threshold)
    for i in np.where(sp)[0]:
        log.append((obs["date"].iloc[i], "spike"))
    d.loc[obs.index[sp], ["adj_close", "close"]] = np.nan
    d = d.dropna(subset=["adj_close"]).reset_index(drop=True)
    return d, pd.DataFrame(log, columns=["date", "rule"])


def gap_jump_truncate(s: pd.DataFrame, long_gaps: list, threshold: float,
                      exempt: set) -> pd.Timestamp | None:
    """Return a new start date if the first observed move after a long gap exceeds
    ``threshold`` (history before the gap is on an unverifiable scale); else None.
    Uses the LAST such gap. ``exempt`` holds verified genuine (ticker-free) dates.
    """
    obs = s["adj_close"].where(~s["ffilled"]).dropna()
    cut = None
    for a, b, _ in long_gaps:
        after = obs.index[obs.index > b]
        before = obs.index[obs.index < a]
        if len(after) == 0 or len(before) == 0:
            continue
        t1 = after[0]
        r = obs.loc[t1] / obs.loc[before[-1]] - 1
        if abs(r) > threshold and t1 not in exempt:
            cut = t1
    return cut


def to_calendar(d: pd.DataFrame, calendar: pd.DatetimeIndex, cfg: Config):
    """Step 4–6 for one stock already passed through vendor_fix."""
    c = cfg.data.cleaning
    d = d.set_index("date")
    win = calendar[(calendar >= d.index.min()) & (calendar <= d.index.max())]
    keep = [c for c in ["close", "adj_close", "volume", "traded_value"] if c in d.columns]
    s = d.reindex(win)[keep]
    s.index.name = "date"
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
        s[col] = s[col].ffill().where(fill | s[col].notna())

    observed = s["adj_close"].notna() & ~s["ffilled"]
    prev = s["adj_close"].where(observed).ffill().shift(1)
    unchanged = s["adj_close"] == prev
    vol = s["volume"]
    s["vol_status"] = np.select(
        [~observed, vol > 0, (vol == 0) & unchanged, (vol == 0) & ~unchanged],
        ["no_price", "traded", "no_trade", "missing"], default="missing")

    ob = s.loc[observed, "adj_close"]
    r = ob.pct_change(fill_method=None)
    big = pd.DataFrame({"ret": r[r.abs() > c.review_move_threshold]})
    if len(big):
        big["prev_date"] = [ob.index[ob.index.get_loc(t) - 1] for t in big.index]
    return s, long_gaps, big


def clean(raw: pd.DataFrame, failed: list[str], universe: pd.DataFrame, cfg: Config) -> CleanResult:
    c = cfg.data.cleaning
    tdy = cfg.ruin.trading_days_per_year
    raw = raw[raw["date"] >= pd.Timestamp(cfg.data.sample_start)]
    manual_path = cfg.data.corporate_actions_file
    if manual_path.exists():
        raw, manual_log = apply_manual(raw, load_manual(manual_path))
    else:
        manual_log = pd.DataFrame()

    # pass 1 (no spike rule) only to build the trading calendar
    pass1 = {t: vendor_fix(g, cfg)[0] for t, g in raw.groupby("ticker", sort=False)}
    calendar = build_calendar(pd.concat(v for v in pass1.values() if len(v)), c.calendar_min_coverage)
    del pass1
    fixed, fixes = {}, []
    for t, g in raw.groupby("ticker", sort=False):
        f, lg = vendor_fix(g, cfg, calendar)
        if len(f):
            fixed[t] = f
        if len(lg):
            fixes.append(lg.assign(ticker=t))
    genuine = set()
    if manual_path.exists():
        mt = load_manual(manual_path)
        genuine = {(r.ticker, r.date) for r in mt.itertuples() if r.action == "keep_genuine"}
    rows, kept, moves, gaps = [], [], [], []
    for tkr in universe["ticker"]:
        rec = {"ticker": tkr}
        if tkr in failed or tkr not in fixed:
            rec["status"] = "excluded:no_data"
            rows.append(rec)
            continue
        s, lg, big = to_calendar(fixed[tkr], calendar, cfg)
        exempt = {d for (t, d) in genuine if t == tkr}
        cut = (gap_jump_truncate(s, lg, c.review_move_threshold, exempt)
               if c.gap_jump_truncate else None)
        if cut is not None:
            dropped = fixed[tkr][fixed[tkr]["date"] < cut]
            fixes.append(pd.DataFrame({"date": dropped["date"], "rule": "gap_jump_truncate",
                                       "ticker": tkr}))
            fixed[tkr] = fixed[tkr][fixed[tkr]["date"] >= cut]
            s, lg, big = to_calendar(fixed[tkr], calendar, cfg)
        observed = s["adj_close"].notna() & ~s["ffilled"]
        fx = pd.concat([f for f in fixes if len(f) and f["ticker"].iloc[0] == tkr] or
                       [pd.DataFrame(columns=["rule"])])["rule"].value_counts()
        rec.update(
            first_date=s.index.min(), last_date=s.index.max(),
            n_days_window=len(s), n_observed=int(observed.sum()),
            observed_years=observed.sum() / tdy,
            n_ffilled=int(s["ffilled"].sum()),
            n_long_gaps=len(lg), days_in_long_gaps=int(sum(x[2] for x in lg)),
            n_stale=int(fx.get("stale", 0) + fx.get("stale_leading", 0)),
            n_spikes=int(fx.get("spike", 0)),
            n_gap_jump_truncated=int(fx.get("gap_jump_truncate", 0)),
            n_vol_missing=int((s["vol_status"] == "missing").sum()),
            n_no_trade=int((s["vol_status"] == "no_trade").sum()),
            n_review_moves=len(big),
        )
        rec["status"] = ("excluded:min_history" if rec["observed_years"] < c.min_history_years
                         else "included")
        rows.append(rec)
        gaps += [{"ticker": tkr, "gap_start": a, "gap_end": b, "n_days": n, "status": rec["status"]}
                 for a, b, n in lg]
        if len(big):
            moves.append(big.reset_index().assign(ticker=tkr, status=rec["status"]))
        if rec["status"] == "included":
            kept.append(s.reset_index().assign(ticker=tkr))

    fixes_df = (pd.concat(fixes, ignore_index=True) if fixes
                else pd.DataFrame(columns=["date", "rule", "ticker"]))
    report = pd.DataFrame(rows).merge(universe[["ticker", "name", "industry"]], on="ticker", how="left")
    cols = ["date", "ticker", "close", "adj_close", "volume", "ffilled", "vol_status"]
    prices = pd.concat(kept, ignore_index=True)
    prices = prices[cols + [c for c in ["traded_value"] if c in prices.columns]]
    wide = prices.pivot(index="date", columns="ticker", values="adj_close").reindex(calendar)
    return CleanResult(
        prices=prices, adj_close_wide=wide, calendar=calendar, stock_report=report,
        large_moves=pd.concat(moves, ignore_index=True) if moves else pd.DataFrame(),
        long_gaps=pd.DataFrame(gaps), vendor_fixes=fixes_df, manual_log=manual_log,
    )


def clean_benchmark(raw: pd.DataFrame, calendar: pd.DatetimeIndex, cfg: Config):
    raw = raw[raw["date"] >= pd.Timestamp(cfg.data.sample_start)]
    f, _ = vendor_fix(raw, cfg)
    s, lg, _ = to_calendar(f, calendar, cfg)
    return s[["adj_close", "ffilled"]], lg
