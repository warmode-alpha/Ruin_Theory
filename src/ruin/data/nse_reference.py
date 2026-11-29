"""NSE reference files: index constituents, listed equities, delisted companies.

These are snapshots downloaded on a given date. Each saved file carries the
download date in its name so the universe used in a run is always auditable.

Survivorship note: ``ind_nifty500list.csv`` lists TODAY's constituents. Using it
for a 20-year back-test selects stocks that, by construction, survived and
grew large enough to be in the index today. See paper/methods.md.
"""
from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import pandas as pd
import requests

NSE_BASE = "https://nsearchives.nseindia.com/content"
URLS = {
    "nifty500": f"{NSE_BASE}/indices/ind_nifty500list.csv",
    "equity_listed": f"{NSE_BASE}/equities/EQUITY_L.csv",
    "delisted": f"{NSE_BASE}/equities/delisted.csv",
}
_HEADERS = {"User-Agent": "Mozilla/5.0 (research data download)"}


def fetch_csv(key: str, reference_dir: Path, today: date | None = None) -> Path:
    """Download an NSE reference CSV and save it as <key>_<YYYYMMDD>.csv."""
    today = today or date.today()
    r = requests.get(URLS[key], headers=_HEADERS, timeout=60)
    r.raise_for_status()
    reference_dir.mkdir(parents=True, exist_ok=True)
    out = reference_dir / f"{key}_{today:%Y%m%d}.csv"
    out.write_bytes(r.content)
    return out


def latest(key: str, reference_dir: Path) -> Path:
    files = sorted(reference_dir.glob(f"{key}_*.csv"))
    if not files:
        raise FileNotFoundError(f"no {key}_*.csv in {reference_dir}; run `python -m ruin download`")
    return files[-1]


def read_nifty500(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return pd.DataFrame({
        "ticker": df["Symbol"].str.strip(),
        "name": df["Company Name"].str.strip(),
        "industry": df["Industry"].str.strip(),
        "isin": df["ISIN Code"].str.strip(),
        "in_universe_from": pd.NaT,   # unknown: free source gives current snapshot only
        "in_universe_to": pd.NaT,     # NaT = still a member
    })


def read_delisted(path: Path) -> pd.DataFrame:
    raw = path.read_text(errors="replace")
    df = pd.read_csv(io.StringIO(raw)).iloc[:, :4]
    df.columns = ["ticker", "name", "delisted_date", "delisting_type"]
    df = df.dropna(subset=["ticker"])
    df["ticker"] = df["ticker"].str.strip()
    df["delisting_type"] = df["delisting_type"].str.strip()
    df["delisted_date"] = pd.to_datetime(df["delisted_date"], format="%d-%b-%y", errors="coerce")
    return df


def read_equity_listed(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["DATE OF LISTING"] = pd.to_datetime(df["DATE OF LISTING"], format="%d-%b-%Y", errors="coerce")
    return df.rename(columns={"SYMBOL": "ticker", "NAME OF COMPANY": "name",
                              "SERIES": "series", "DATE OF LISTING": "listing_date",
                              "ISIN NUMBER": "isin"})[["ticker", "name", "series", "listing_date", "isin"]]
