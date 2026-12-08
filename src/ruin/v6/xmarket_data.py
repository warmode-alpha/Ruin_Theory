"""Cross-market data from Yahoo Finance (survivorship-BIASED: only firms listed today).

For each market: every common stock Yahoo lists on the main exchange today (screener, all sizes), daily
adjusted close (split- and dividend-adjusted = total-return proxy), volume, and the market's broad index.
Delisted firms are missing by construction; `ruin.v6.xmarket` quantifies the bias on India, where Prowess
gives the survivorship-free truth.

Usage: python -m ruin.v6.xmarket_data [universe|prices] [market ...]
Raw files go to data/raw/xmarket/ (git-ignored).
"""
from __future__ import annotations

import re
import sys
import time

import pandas as pd

from ..config import PROJECT_ROOT

RAW = PROJECT_ROOT / "data" / "raw" / "xmarket"
START = "2000-01-01"

# exchange codes (Yahoo), symbol filter for common stocks, broad index (price index unless noted; total-return
# index where Yahoo has one), currency
MARKETS = {
    "brazil": dict(ex=["SAO"], pat=r"^[A-Z]{4}(3|4|5|6|11)\.SA$", index="^BVSP"),          # Ibovespa is a TR index
    "korea": dict(ex=["KSC"], pat=r"^\d{5}0\.KS$", index="^KS11"),                         # KOSPI, price
    "taiwan": dict(ex=["TAI"], pat=r"^[1-9]\d{3}\.TW$", index="^TWII"),                    # TAIEX, price
    "indonesia": dict(ex=["JKT"], pat=r"^[A-Z]{4}\.JK$", index="^JKSE"),                   # JCI, price
    "south_africa": dict(ex=["JNB"], pat=r"^[A-Z0-9]{2,5}\.JO$", index="^J200.JO"),        # JSE Top 40, price
    "in_yahoo": dict(ex=["NSI"], pat=r"^[A-Z0-9&\-]+\.NS$", index="^CRSLDX"),           # India survivors (Nifty 500)
    "china": dict(ex=["SHH", "SHZ"], pat=r"^(60\d{4}\.SS|68\d{4}\.SS|00\d{4}\.SZ|30\d{4}\.SZ)$",
                  index="000001.SS"),                                                     # SSE Composite, price
    "us": dict(ex=["NYQ", "NMS", "NGM", "NCM"], pat=r"^[A-Z]{1,5}$", index="^SP500TR"),     # S&P 500 TR
}
INDEX_FALLBACK = {"us": ["^SP500TR", "^GSPC"]}


def universe(market: str) -> pd.DataFrame:
    import yfinance as yf
    from yfinance import EquityQuery as Q
    spec = MARKETS[market]
    rows = []
    for ex in spec["ex"]:
        off = 0
        while True:
            for k in range(10):                                     # screener is rate-limited at times
                try:
                    r = yf.screen(Q("eq", ["exchange", ex]), size=250, offset=off,
                                  sortField="intradaymarketcap", sortAsc=False)
                    break
                except Exception:                                   # noqa: BLE001
                    time.sleep(min(120, 3 * 2 ** k))
            else:
                raise RuntimeError(f"screen failed {ex} {off}")
            q = r.get("quotes", [])
            rows += [{"symbol": x["symbol"], "exchange": ex, "type": x.get("quoteType"),
                      "name": x.get("longName") or x.get("shortName"), "mcap": x.get("marketCap"),
                      "currency": x.get("currency")} for x in q]
            off += 250
            if not q or off >= r.get("total", 0):
                break
    u = pd.DataFrame(rows).drop_duplicates("symbol")
    u = u[(u["type"] == "EQUITY") & u["symbol"].str.match(spec["pat"])]
    if market == "us":
        u = u[~u["name"].fillna("").str.contains(r"\b(Acquisition|Fund|Trust|ETF|Warrant|Units?)\b", regex=True)]
    return u.reset_index(drop=True)


def download(symbols, batch=100):
    import yfinance as yf
    close, vol = [], []
    for i in range(0, len(symbols), batch):
        chunk = list(symbols[i:i + batch])
        d = pd.DataFrame()
        for k in range(12):                                         # Yahoo rate-limits (429): back off
            try:
                d = yf.download(chunk, start=START, auto_adjust=True, progress=False, threads=4,
                                group_by="column")
            except Exception:                                       # noqa: BLE001
                d = pd.DataFrame()
            got = 0 if d.empty else int((d["Close"].notna().sum() > 0).sum()) if d["Close"].ndim == 2 else 1
            if got >= 0.7 * len(chunk):
                break
            print(f"  batch {i}: {got}/{len(chunk)} returned, retry {k}", flush=True)
            time.sleep(min(600, 30 * 2 ** k))
        if d.empty:
            continue
        if d.empty:
            continue
        c, v = d["Close"], d["Volume"]
        if isinstance(c, pd.Series):
            c, v = c.to_frame(chunk[0]), v.to_frame(chunk[0])
        time.sleep(3)
        close.append(c)
        vol.append(v)
        print(f"  {i + len(chunk)}/{len(symbols)}", flush=True)
    return pd.concat(close, axis=1), pd.concat(vol, axis=1)


def step_universe(markets):
    RAW.mkdir(parents=True, exist_ok=True)
    for m in markets:
        u = universe(m)
        if m in ("us", "china"):           # 5,000+ listings: a random 2,000 keeps the download feasible
            u.to_csv(RAW / f"{m}_universe_full.csv", index=False)
            u = u.sample(2000, random_state=20261204)
        u.to_csv(RAW / f"{m}_universe.csv", index=False)
        print(m, len(u))


def step_prices(markets):
    import yfinance as yf
    for m in markets:
        if (RAW / f"{m}_index.parquet").exists():
            continue
        u = pd.read_csv(RAW / f"{m}_universe.csv", dtype={"symbol": str}, keep_default_na=False)
        u = u[u["symbol"] != ""]
        c, v = download(u["symbol"].tolist())
        c.to_parquet(RAW / f"{m}_close.parquet")
        v.to_parquet(RAW / f"{m}_volume.parquet")
        for ix in INDEX_FALLBACK.get(m, [MARKETS[m]["index"]]):
            d = yf.download(ix, start=START, auto_adjust=True, progress=False)
            if len(d) > 2000:
                d["Close"].squeeze().rename("index").to_frame().assign(symbol=ix).to_parquet(RAW / f"{m}_index.parquet")
                break
        print(m, c.shape, ix)


if __name__ == "__main__":
    steps = [a for a in sys.argv[1:] if a in ("universe", "prices")] or ["universe", "prices"]
    mk = [a for a in sys.argv[1:] if a in MARKETS] or list(MARKETS)
    for s in steps:
        {"universe": step_universe, "prices": step_prices}[s](mk)
