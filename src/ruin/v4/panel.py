"""Point-in-time stock characteristics from the Prowess NSE price file.

Everything here is measured ON OR BEFORE the start date s (no look-ahead):

  mcap      NSE market capitalisation (Rs) on the last trading day <= s (Prowess
            ``market_cap_rs_million`` x 1e6), carried at most 10 trading days
  close     unadjusted NSE closing price on that day (Rs)
  mcap_rank rank by mcap among ALL NSE companies with a market cap that day (1 = largest),
            not only the liquidity-eligible ones
  bucket    SEBI/AMFI size classes applied point-in-time: Large = rank 1-100,
            Mid = 101-250, Small = 251-500, Micro = 501+
  top500    mcap_rank <= 500: a point-in-time proxy for Nifty 500 membership (the index is
            built from the top ~500 by full market cap, subject to liquidity screens)
  sme       NSE SME (Emerge) platform at s. Prowess has no series field. SME shares trade
            only in fixed lots (typically 1,000-10,000 shares) while main-board shares trade
            in single shares, so the greatest common divisor of the stock's daily traded
            quantities over the trailing 63 rows is >= 100 for an SME stock and almost
            always 1 for a main-board stock. Stocks that migrate to the main board lose the
            flag after migration.
  penny     close < Rs 10

Execution data (daily, wide, on the empirical calendar), used by the exit-rule study:
  open_frac open_t / close_t (same-day ratio, so corporate actions cancel); the fill
            price of a market order at the open in adjusted terms is A_t * open_frac_t
  locked    lower-circuit lock: high_t == low_t (one price all day) and close_t < close_{t-1};
            sellers queue at the limit price and most cannot trade. Treated as "cannot sell".
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..config import Config

log = logging.getLogger(__name__)
BUCKETS = ["Large", "Mid", "Small", "Micro"]
BUCKET_EDGES = [0, 100, 250, 500, np.inf]


def _raw(cfg: Config, cols) -> pd.DataFrame:
    from ..data.prowess_source import _p
    ex = cfg.data.prowess["exchange"]
    d = pd.read_parquet(_p(cfg, "price_parquet_dir") / f"prices_{ex}.parquet", columns=["co_code", "date"] + cols)
    d["date"] = pd.to_datetime(d["date"])
    uni = pd.read_csv(cfg.data.reference_dir / "prowess_universe.csv")
    d["ticker"] = d["co_code"].map(dict(zip(uni["co_code"], uni["ticker"])))
    return d.dropna(subset=["ticker"])


def wide(cfg: Config, col: str, calendar: pd.DatetimeIndex, tickers) -> pd.DataFrame:
    d = _raw(cfg, [col])
    d = d[d["ticker"].isin(set(tickers))]
    w = d.pivot_table(index="date", columns="ticker", values=col, aggfunc="last")
    return w.reindex(index=calendar, columns=list(tickers))


def start_characteristics(cfg: Config, calendar: pd.DatetimeIndex, starts) -> pd.DataFrame:
    """Long table (start_date, ticker): mcap, close, mcap_rank, bucket, top500, penny, sme."""
    d = _raw(cfg, ["closing_price", "market_cap_rs_million", "traded_qty"])
    d = d.sort_values(["ticker", "date"])
    starts = pd.DatetimeIndex(sorted(starts))
    rows = []
    allcal = pd.DatetimeIndex(sorted(d["date"].unique()))
    for s in starts:
        lo = allcal[max(0, allcal.searchsorted(s, "right") - 10)]
        x = d[(d["date"] <= s) & (d["date"] >= lo)].groupby("ticker").last()
        x = x[x["market_cap_rs_million"] > 0]
        r = x["market_cap_rs_million"].rank(ascending=False, method="first")
        rows.append(pd.DataFrame({"start_date": s, "ticker": x.index, "mcap": x["market_cap_rs_million"] * 1e6,
                                  "close": x["closing_price"], "mcap_rank": r.to_numpy()}))
    out = pd.concat(rows, ignore_index=True)
    out["bucket"] = pd.cut(out["mcap_rank"], BUCKET_EDGES, labels=BUCKETS).astype(str)
    out["top500"] = out["mcap_rank"] <= 500
    out["penny"] = out["close"] < 10
    out = out.merge(_sme_flags(d, starts), on=["start_date", "ticker"], how="left")
    out["sme"] = out["sme"].fillna(False).astype(bool)
    return out


def _sme_flags(d: pd.DataFrame, starts: pd.DatetimeIndex, window: int = 63, min_gcd: int = 100) -> pd.DataFrame:
    rows = []
    for t, g in d[["ticker", "date", "traded_qty"]].dropna().groupby("ticker"):
        q = g["traded_qty"].to_numpy()
        if not np.all(np.isfinite(q)) or len(q) == 0:
            continue
        q = np.round(q).astype(np.int64)
        dates = g["date"].to_numpy()
        ends = np.searchsorted(dates, starts.to_numpy(), side="right")
        for s, e in zip(starts, ends):
            if e == 0:
                continue
            seg = q[max(0, e - window):e]
            seg = seg[seg > 0]
            if len(seg) < 10:
                continue
            rows.append((s, t, int(np.gcd.reduce(seg)) >= min_gcd))
    return pd.DataFrame(rows, columns=["start_date", "ticker", "sme"])


def execution_data(cfg: Config, calendar: pd.DatetimeIndex, tickers) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(open_frac, locked) wide on the calendar. NaN open_frac = no trade that day."""
    d = _raw(cfg, ["opening_price", "high_price", "low_price", "closing_price"])
    d = d[d["ticker"].isin(set(tickers))].sort_values(["ticker", "date"])
    prev = d.groupby("ticker")["closing_price"].shift()
    d["open_frac"] = d["opening_price"] / d["closing_price"]
    d.loc[~(d["open_frac"] > 0), "open_frac"] = np.nan
    d["locked"] = (d["high_price"] == d["low_price"]) & (d["closing_price"] < prev * 0.999)
    of = d.pivot_table(index="date", columns="ticker", values="open_frac", aggfunc="last")
    lk = d.pivot_table(index="date", columns="ticker", values="locked", aggfunc="last")
    return (of.reindex(index=calendar, columns=list(tickers)),
            lk.reindex(index=calendar, columns=list(tickers)).fillna(False).astype(bool))


def value_weighted_index(cfg: Config, prices: pd.DataFrame, elig: pd.DataFrame, mcap: pd.DataFrame,
                         members: str = "eligible") -> pd.Series:
    """Daily value-weighted total-return index.

    Weights = previous day's market cap. members: "eligible" (stocks liquidity-eligible at the
    latest monthly start date), "top100" (rank <= 100 by previous-day mcap among stocks with a
    price), or "all". Returns of a stock on a day without a trade are not counted that day.
    """
    r = prices.pct_change(fill_method=None)
    w = mcap.shift(1)
    if members == "eligible":
        e = elig[elig["eligible"]].assign(v=1.0).pivot_table(index="start_date", columns="ticker", values="v")
        e = e.reindex(columns=prices.columns).reindex(prices.index, method="ffill")
        w = w.where(e.fillna(0) > 0)
    elif members == "top100":
        rk = w.rank(axis=1, ascending=False)
        w = w.where(rk <= 100)
    w = w.where(r.notna())
    ret = (r * w).sum(axis=1) / w.sum(axis=1)
    return (1 + ret.fillna(0)).cumprod()
