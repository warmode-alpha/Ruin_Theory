"""Free data source: Yahoo Finance via yfinance (survivors only).

Prices
  * ``Close``     — split-adjusted close.
  * ``Adj Close`` — split- AND dividend-adjusted close; ratios of Adj Close give
    total-return price relatives (dividends reinvested), which is what a
    buy-and-hold investor actually experiences. We use it for ruin.
  * ``Volume``    — split-adjusted share volume; Close × Volume ≈ traded value (INR).

Limitations (documented in paper/methods.md):
  * Delisted NSE stocks are generally absent (Yahoo drops them) → survivorship bias.
  * ^NSEI history on Yahoo starts 2007-09-17.
Downloads run sequentially (threads=False): threaded runs hit a SQLite
timezone-cache lock ("database is locked") in testing. Failed tickers are retried
once individually; anything still failing is logged, never silently dropped.
"""
from __future__ import annotations

import logging
import time

import pandas as pd
import yfinance as yf

from ..config import Config
from .base import PRICE_COLUMNS, PriceSource, register
from . import nse_reference as nse

log = logging.getLogger(__name__)

_COLMAP = {"Close": "close", "Adj Close": "adj_close", "Volume": "volume",
           "Stock Splits": "split_ratio", "Dividends": "dividend"}


def _download(symbols: list[str], start: str, end: str | None) -> dict[str, pd.DataFrame]:
    df = yf.download(symbols, start=start, end=end, auto_adjust=False, actions=True,
                     group_by="ticker", progress=False, threads=False)
    out = {}
    for s in symbols:
        if s not in df.columns.get_level_values(0):
            continue
        d = df[s].dropna(how="all", subset=[c for c in ["Close", "Adj Close"] if c in df[s]])
        if len(d):
            out[s] = d
    return out


def _to_long(sym_frames: dict[str, pd.DataFrame], suffix: str) -> pd.DataFrame:
    parts = []
    for sym, d in sym_frames.items():
        d = d.rename(columns=_COLMAP)
        for c in ["split_ratio", "dividend"]:
            if c not in d:
                d[c] = 0.0
        d = d[["close", "adj_close", "volume", "split_ratio", "dividend"]].copy()
        d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
        d.index.name = "date"
        d["ticker"] = sym[: -len(suffix)] if suffix and sym.endswith(suffix) else sym
        parts.append(d.reset_index())
    if not parts:
        return pd.DataFrame(columns=PRICE_COLUMNS + ["split_ratio", "dividend"])
    long = pd.concat(parts, ignore_index=True)
    long["delisted"] = False
    long["delisting_reason"] = None
    return long[PRICE_COLUMNS + ["split_ratio", "dividend"]]


@register("yfinance")
class YFinanceSource(PriceSource):
    survivorship_free = False

    def universe(self) -> pd.DataFrame:
        return nse.read_nifty500(nse.latest("nifty500", self.cfg.data.reference_dir))

    def prices(self, tickers: list[str], batch_size: int = 50) -> tuple[pd.DataFrame, list[str]]:
        """Return (long price frame, list of tickers with no data)."""
        sfx = self.cfg.data.ticker_suffix
        syms = [t + sfx for t in tickers]
        got: dict[str, pd.DataFrame] = {}
        for i in range(0, len(syms), batch_size):
            batch = syms[i:i + batch_size]
            got.update(_download(batch, self.cfg.data.start_date, self.cfg.data.end_date))
            log.info("downloaded %d/%d", min(i + batch_size, len(syms)), len(syms))
        missing = [s for s in syms if s not in got]
        for s in missing:  # one individual retry
            time.sleep(0.5)
            got.update(_download([s], self.cfg.data.start_date, self.cfg.data.end_date))
        failed = [s[: -len(sfx)] for s in syms if s not in got]
        return _to_long(got, sfx), failed

    def benchmark(self) -> pd.DataFrame:
        b = self.cfg.data.benchmark_ticker
        return _to_long(_download([b], self.cfg.data.start_date, self.cfg.data.end_date), "")
