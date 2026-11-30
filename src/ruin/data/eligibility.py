"""Point-in-time liquidity eligibility at each rolling start date.

A stock is eligible as a portfolio member at start date s only if, over the
trailing ``lookback_days`` trading days before s:
  1. it has a live (observed) price on s;
  2. at least ``min_volume_days`` days have known volume (traded or no-trade);
  3. no-trade days / days with known volume <= ``max_zero_volume_share``;
  4. median traded value (close x volume on traded days) >= threshold_s, where
         threshold_s = base threshold x CPI(year of s) / CPI(base year)
     i.e. Rs 1 crore in base-year rupees, deflated to the rupees of year s.

Prowess (``no_row_means_no_trade``): the vendor stores no row on a day without
trades, so every calendar day between a stock's first and last trade counts as a
day with KNOWN volume, and days without a trade (short gaps, suspensions) count as
no-trade days. Traded value is the vendor's turnover, not close x volume.

Only information available on s is used, so there is no look-ahead. The full-
history median used earlier penalised long-lived stocks: nominal traded values
in 2005 were far lower than today.

CPI: World Bank FP.CPI.TOTL (India, annual). Years after the last published
year are extrapolated at the last observed annual inflation rate (logged).
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
import requests

from ..config import Config

log = logging.getLogger(__name__)
WB_URL = "https://api.worldbank.org/v2/country/IND/indicator/FP.CPI.TOTL?format=json&per_page=200"


def fetch_cpi(cfg: Config) -> pd.Series:
    """Annual India CPI (2010=100); cached at data/reference/cpi_india_worldbank.csv."""
    path = cfg.data.reference_dir / "cpi_india_worldbank.csv"
    if not path.exists():
        js = requests.get(WB_URL, timeout=60).json()[1]
        df = pd.DataFrame([{"year": int(r["date"]), "cpi": r["value"]} for r in js if r["value"]])
        df.sort_values("year").to_csv(path, index=False)
    s = pd.read_csv(path).set_index("year")["cpi"].sort_index()
    return s


def cpi_with_extrapolation(cpi: pd.Series, years: range) -> tuple[pd.Series, list[int]]:
    last = cpi.index.max()
    g = cpi.loc[last] / cpi.loc[last - 1]
    out, extrap = cpi.copy(), []
    for y in years:
        if y > last:
            out.loc[y] = cpi.loc[last] * g ** (y - last)
            extrap.append(y)
    return out.sort_index(), extrap


def month_starts(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First trading day of each calendar month."""
    s = pd.Series(calendar, index=calendar)
    return pd.DatetimeIndex(s.groupby([calendar.year, calendar.month]).min().values)


def eligibility(prices: pd.DataFrame, calendar: pd.DatetimeIndex, cfg: Config):
    e = cfg.data.eligibility
    starts = month_starts(calendar)
    cpi, extrap = cpi_with_extrapolation(fetch_cpi(cfg), range(starts.min().year, starts.max().year + 1))
    base = cpi.loc[e.traded_value_base_year]
    thr_by_year = {y: e.min_median_traded_value_inr * cpi.loc[y] / base for y in sorted(set(starts.year))}

    has_tv = "traded_value" in prices.columns
    wide = {k: prices.pivot(index="date", columns="ticker", values=k).reindex(calendar)
            for k in ["close", "volume", "vol_status", "ffilled"] + (["traded_value"] if has_tv else [])}
    observed = wide["vol_status"].isin(["traded", "no_trade", "missing"])
    if e.no_row_means_no_trade:
        known = wide["vol_status"].notna()                 # every in-life calendar day
        notrade = known & (wide["vol_status"] != "traded")
    else:
        known = wide["vol_status"].isin(["traded", "no_trade"])
        notrade = wide["vol_status"] == "no_trade"
    tv = (wide["traded_value"] if has_tv else wide["close"] * wide["volume"]).where(
        wide["vol_status"] == "traded")

    L = e.lookback_days
    n_known = known.rolling(L, min_periods=1).sum().shift(1)
    n_notrade = notrade.rolling(L, min_periods=1).sum().shift(1)
    med_tv = tv.rolling(L, min_periods=1).median().shift(1)
    on_start = observed | wide["ffilled"].fillna(False).astype(bool)

    rows = []
    for s in starts:
        thr = thr_by_year[s.year]
        has_price = on_start.loc[s]
        enough = n_known.loc[s] >= e.min_volume_days
        zshare = n_notrade.loc[s] / n_known.loc[s].replace(0, np.nan)
        liquid = med_tv.loc[s] >= thr
        reason = np.select(
            [~has_price, ~enough, zshare > e.max_zero_volume_share, ~liquid],
            ["no_price", "insufficient_volume_data", "zero_volume", "low_traded_value"],
            default="eligible")
        rows.append(pd.DataFrame({"start_date": s, "ticker": wide["close"].columns, "reason": reason,
                                  "median_traded_value": med_tv.loc[s].values,
                                  "zero_volume_share": zshare.values, "threshold_inr": thr}))
    out = pd.concat(rows, ignore_index=True)
    out = out[out["reason"] != "no_price"].reset_index(drop=True)  # not yet listed / delisted
    out["eligible"] = out["reason"] == "eligible"
    meta = {"cpi_years_extrapolated": extrap,
            "cpi_last_published_year": int(fetch_cpi(cfg).index.max()),
            "threshold_inr_by_year": {int(k): round(float(v)) for k, v in thr_by_year.items()}}
    log.info("eligibility meta %s", json.dumps(meta))
    return out, meta
