"""Survivorship-bias audit.

Quantifies what the free dataset is missing, so the bias can be stated
precisely in the paper rather than hand-waved:

1. Current Nifty 500 stocks for which the vendor returned no data.
2. NSE delistings within the sample window (from NSE's own delisted.csv),
   split by delisting type. Compulsory delistings and liquidations are the
   closest proxy for "failed" firms — exactly the paths that end in ruin.
3. Whether the vendor has ANY price data for those delisted tickers.
4. Late entrants: current constituents listed after the sample start; their
   inclusion is conditioned on later success (look-ahead in selection).
"""
from __future__ import annotations

import pandas as pd

from ..config import Config
from . import nse_reference as nse
from .yfinance_source import _download


def audit(cfg: Config, universe: pd.DataFrame, failed: list[str]) -> dict[str, pd.DataFrame]:
    ref = cfg.data.reference_dir
    start = pd.Timestamp(cfg.data.start_date)
    delisted = nse.read_delisted(nse.latest("delisted", ref))
    in_window = delisted[delisted["delisted_date"] >= start].copy()

    # vendor availability for delisted tickers (batched, sequential)
    syms = [t + cfg.data.ticker_suffix for t in in_window["ticker"]]
    have: set[str] = set()
    for i in range(0, len(syms), 50):
        have |= set(_download(syms[i:i + 50], cfg.data.start_date, None))
    in_window["vendor_has_data"] = [s in have for s in syms]

    by_type = (in_window.groupby("delisting_type")
               .agg(n_delisted=("ticker", "size"), n_vendor_has_data=("vendor_has_data", "sum"))
               .reset_index())

    listed = nse.read_equity_listed(nse.latest("equity_listed", ref))
    late = universe.merge(listed[["ticker", "listing_date"]], on="ticker", how="left")
    late = late[late["listing_date"] > start][["ticker", "name", "listing_date"]]

    return {
        "vendor_missing_current": universe[universe["ticker"].isin(failed)][["ticker", "name", "industry"]],
        "delisted_in_window": in_window,
        "delisted_by_type": by_type,
        "late_entrants": late.sort_values("listing_date"),
    }
