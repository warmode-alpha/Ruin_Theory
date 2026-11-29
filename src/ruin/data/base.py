"""Pluggable price-data sources.

Every source returns prices in the same long format so the rest of the
pipeline never needs to know where data came from. This is what lets us later
swap the free yfinance source (survivors only) for a survivorship-free dataset
(e.g. CMIE Prowess / Refinitiv / a CSV that includes delisted stocks).

Canonical long format (one row per ticker-date):
    date (datetime64), ticker (str), close, adj_close, volume (float),
    delisted (bool, True on/after the last date of a stock that left the market),
    delisting_reason (str | None)  # e.g. "bankruptcy", "merger", "voluntary"

Universe format: DataFrame with columns ticker, name, industry, isin,
in_universe_from, in_universe_to (None = still a member).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

import pandas as pd

from ..config import Config

PRICE_COLUMNS = ["date", "ticker", "close", "adj_close", "volume", "delisted", "delisting_reason"]
UNIVERSE_COLUMNS = ["ticker", "name", "industry", "isin", "in_universe_from", "in_universe_to"]


class PriceSource(ABC):
    """Interface every data source implements."""

    #: True only if the source includes stocks that were delisted / failed.
    survivorship_free: bool = False

    def __init__(self, cfg: Config):
        self.cfg = cfg

    @abstractmethod
    def universe(self) -> pd.DataFrame:
        """Return the investable universe in UNIVERSE_COLUMNS format."""

    @abstractmethod
    def prices(self, tickers: list[str]) -> tuple[pd.DataFrame, list[str]]:
        """Return (daily prices in PRICE_COLUMNS format, tickers that returned no data)."""

    @abstractmethod
    def benchmark(self) -> pd.DataFrame:
        """Return benchmark (Nifty 50) prices in PRICE_COLUMNS format."""


_REGISTRY: dict[str, Callable[[Config], PriceSource]] = {}


def register(name: str):
    def deco(cls):
        _REGISTRY[name] = cls
        return cls
    return deco


def get_source(cfg: Config) -> PriceSource:
    try:
        return _REGISTRY[cfg.data.source](cfg)
    except KeyError:
        raise ValueError(
            f"Unknown data source '{cfg.data.source}'. Registered: {sorted(_REGISTRY)}"
        ) from None


def validate_prices(df: pd.DataFrame) -> None:
    missing = set(PRICE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"price frame missing columns: {sorted(missing)}")
    if df.duplicated(["ticker", "date"]).any():
        raise ValueError("duplicate (ticker, date) rows")
