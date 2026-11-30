"""Survivorship-free data source: CMIE Prowess dx export (v3 of the data).

Files (see data/raw/prowess/README_export.txt and the README in every price zip)
  * company master (batch 132885): one row per company, NSE/BSE listing, delisting and
    suspension dates, "[MERGED]" name tag;
  * M&A events (batch 132885): used only to classify why a stock stopped trading;
  * daily prices (batch 132886): one row per company x exchange x trading day, NSE and BSE,
    2005-08-01..2026-09-30. Prowess stores NO row on a day without trades;
  * Nifty 50 Total Returns Index (NSE download) as the benchmark.

Price construction (one exchange per company, config prowess.exchange = NSE)
---------------------------------------------------------------------------
``adj_close`` is a total-return index A_t = prod_{u<=t} g_u with daily gross return

    g_t = close_t / close_{t-1}            on days WITHOUT an ex-date flag
    g_t = Prowess ``returns``_t            on flagged days (XD dividend, XB bonus, SS split,
                                           XR rights, XA arrangement/demerger, CS consolidation ...)

Why not use Prowess ``returns`` on every day? On unflagged days it equals the raw close
ratio except in 643 rows (471 firms), 597 of which are a placeholder 1.0000 after a
trading gap although the price moved. The raw close ratio is exact there. On flagged
days Prowess ``returns`` already include the dividend: on 13,476 NSE ex-dividend rows with
a matching dividend record, returns = (close_t + DPS)/close_{t-1} in 99.8% of cases. So
A_t is split-, bonus-, rights- AND dividend-adjusted, the same definition as Yahoo's Adj
Close used in v2.

Unadjusted actions: on a flagged day where the Prowess return itself still implies
|move| > ``prowess.flagged_unadjusted_move`` (35%), the corporate action was not (or only
partly) adjusted. Seen for demergers (XA: Jindal Stainless 2015, IDFC 2015, Future
Enterprises 2016, Tata Motors 2025, HEG 2026) and capital reductions / consolidations
(XE, XECS). The ex-day return is set to 0 (g_t = 1), i.e. the holder's wealth is
assumed unchanged that day, the same rule as the v2 manual ``demerger`` correction. It
costs one day's true return. Every such row is logged in prowess_return_fixes.csv.

Traded value = Prowess turnover (Rs million) x 1e6; volume = traded quantity.
"""
from __future__ import annotations

import glob
import io
import logging
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, Config
from .base import PRICE_COLUMNS, PriceSource, register

log = logging.getLogger(__name__)

MASTER = "132885_1_5_20261129_200225_dat.txt"
MA = "132885_1_220_20261129_200225_dat.txt"
PRICE_COLS = ["co_code", "company_name", "date", "closing_price", "ex_date_flags", "returns",
              "traded_qty", "traded_value_rs_million", "market_cap_rs_million"]
MERGER_EVENTS_WINDOW = (-730, 365)   # days relative to last trade in which an M&A event counts


def _p(cfg: Config, key: str) -> Path:
    return PROJECT_ROOT / cfg.data.prowess[key]


def _read_meta(cfg: Config, name: str, **kw) -> pd.DataFrame:
    with zipfile.ZipFile(_p(cfg, "meta_zip")) as z:
        member = next(n for n in z.namelist() if n.endswith(name))
        return pd.read_csv(io.BytesIO(z.read(member)), **kw)


# ---------------------------------------------------------------------------
# ingest: zipped CSV parts -> one parquet per exchange
# ---------------------------------------------------------------------------
def ingest_prices(cfg: Config) -> dict[str, int]:
    import pyarrow as pa
    import pyarrow.csv as pc
    import pyarrow.parquet as pq
    out_dir = _p(cfg, "price_parquet_dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    zips = sorted(glob.glob(str(PROJECT_ROOT / cfg.data.prowess["price_zip_glob"])))
    if not zips:
        raise FileNotFoundError(f"no Prowess price zips at {cfg.data.prowess['price_zip_glob']}")
    opts = pc.ConvertOptions(null_values=["NA"], strings_can_be_null=True,
                             column_types={"co_code": pa.int64(), "date": pa.date32(),
                                           "ex_date_flags": pa.string()})
    tabs: dict[str, list] = {"NSE": [], "BSE": []}
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            for name in sorted(n for n in z.namelist() if n.startswith("prices/") and n.endswith(".csv")):
                ex = "NSE" if "_NSE_" in name else "BSE"
                tabs[ex].append(pc.read_csv(io.BytesIO(z.read(name)), convert_options=opts))
    counts = {}
    for ex, t in tabs.items():
        t = pa.concat_tables(t)
        pq.write_table(t, out_dir / f"prices_{ex}.parquet", compression="zstd")
        counts[ex] = t.num_rows
    log.info("ingested Prowess prices %s from %d zips", counts, len(zips))
    return counts


# ---------------------------------------------------------------------------
# master, tickers, exits
# ---------------------------------------------------------------------------
def load_master(cfg: Config) -> pd.DataFrame:
    m = _read_meta(cfg, MASTER, sep="|", na_values="NA", dtype=str)
    for c in [c for c in m if c.endswith("_date")]:
        m[c] = pd.to_datetime(m[c])
    m["co_code"] = m["co_code"].astype(int)
    m["merged_tag"] = m["company_name"].str.contains(r"\[MERGED\]", regex=True)
    return m


def _norm(s: pd.Series) -> pd.Series:
    return (s.fillna("").str.upper().str.replace(r"\[MERGED\]", "", regex=True)
            .str.replace(r"[^A-Z0-9]", "", regex=True))


def assign_tickers(master: pd.DataFrame, codes) -> pd.Series:
    """co_code -> ticker: NSE symbol if unique among priced companies, else SYMBOL_cocode."""
    m = master.set_index("co_code").loc[list(codes)]
    sym = m["nse_symbol"].fillna("").str.strip()
    dup = sym.duplicated(keep=False) | (sym == "")
    t = sym.where(~dup, sym + "_" + m.index.astype(str))
    t = t.where(sym != "", "CO" + m.index.astype(str))
    assert t.is_unique
    return t


def classify_exits(cfg: Config, span: pd.DataFrame, master: pd.DataFrame, data_end: pd.Timestamp) -> pd.DataFrame:
    """One row per company: exited?, exit class, delisting return delta.

    exited  <=> last trade more than ``exit_min_days_before_end`` calendar days before the
                data end, or an NSE delisting date on/before the data end.
    class   merger              "[MERGED]" name tag, or target of a Merger deal with an event
                                within [-730, +365] days of the last trade
            voluntary_delisting target of an M&A "Delisting" event in that window (promoter
                                buys out minority holders, typically at or above market)
            compulsory_delisting / liquidation   NSE official delisting type (overrides M&A events)
            delisted_other      NSE delisting date, no merger/offer evidence
            suspended           NSE suspension date, no delisting date
            stopped_trading     no prices, no recorded reason
    delta   delisting.delta_merger for merger / voluntary_delisting, else delisting.delta_other
    """
    p, dl = cfg.data.prowess, cfg.data.delisting
    x = span.join(master.set_index("co_code")[["company_name", "merged_tag", "nse_delist_date",
                                               "nse_suspended_from_date", "nse_suspended_to_date"]])
    x["exited"] = ((data_end - x["last_date"]).dt.days > p["exit_min_days_before_end"]) | \
                  (x["nse_delist_date"] <= data_end)
    ev = _read_meta(cfg, MA, sep="|", na_values="NA", dtype=str)
    ev["co_code"] = ev["co_code"].astype(int)
    ev["me_event_date"] = pd.to_datetime(ev["me_event_date"])
    ev = ev[ev["co_code"].isin(x.index)]
    ev = ev[_norm(ev["entity_name_mst"]).values == _norm(x.loc[ev["co_code"], "company_name"]).values]
    ev = ev.join(x["last_date"], on="co_code")
    lag = (ev["me_event_date"] - ev["last_date"]).dt.days
    ev = ev[lag.between(*MERGER_EVENTS_WINDOW)]
    merger_ev = set(ev.loc[ev["mr_info_full_name"] == "Merger", "co_code"])
    offer_ev = set(ev.loc[ev["event_name"] == "Delisting", "co_code"])
    # NSE's own delisting list (partial, ~330 firms) carries the official type; it
    # overrides the M&A-event evidence (not the [MERGED] tag).
    x["nse_official_type"] = None
    nse_path = cfg.data.reference_dir / "delisted_20261129.csv"
    if nse_path.exists():
        from .nse_reference import read_delisted
        off = read_delisted(nse_path).drop_duplicates("ticker").set_index("ticker")
        sym = master.set_index("co_code").loc[x.index, "nse_symbol"]
        typ = sym.map(off["delisting_type"])
        when = sym.map(off["delisted_date"])
        close_in_time = (when - x["last_date"]).dt.days.between(-30, 3 * 365)
        x["nse_official_type"] = typ.where(close_in_time)
    off_t = x["nse_official_type"].fillna("")
    cls = np.select(
        [~x["exited"], x["merged_tag"],
         off_t.str.startswith("Voluntary"), off_t.str.startswith("Compulsory"),
         off_t.str.contains("Liquidation"),
         x.index.isin(merger_ev), x.index.isin(offer_ev),
         x["nse_delist_date"].notna(), x["nse_suspended_from_date"].notna()],
        ["alive", "merger", "voluntary_delisting", "compulsory_delisting", "liquidation",
         "merger", "voluntary_delisting", "delisted_other", "suspended"],
        default="stopped_trading")
    x["exit_class"] = cls
    x["delta"] = np.where(np.isin(cls, ["merger", "voluntary_delisting"]), dl["delta_merger"],
                          np.where(cls == "alive", np.nan, dl["delta_other"]))
    return x.reset_index()


# ---------------------------------------------------------------------------
# prices -> canonical long format
# ---------------------------------------------------------------------------
def build_long(cfg: Config, raw: pd.DataFrame, tickers: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prowess exchange rows -> PRICE_COLUMNS (+ traded_value). Returns (long, return-fix log)."""
    thr = cfg.data.prowess["flagged_unadjusted_move"]
    d = raw.sort_values(["co_code", "date"]).reset_index(drop=True)
    d["date"] = pd.to_datetime(d["date"])
    first = ~d["co_code"].duplicated()
    cr = d["closing_price"] / d.groupby("co_code")["closing_price"].shift()
    flagged = d["ex_date_flags"].notna()
    ret = d["returns"]
    g = np.where(flagged, ret, cr)
    unadj = flagged & ((ret - 1).abs() > thr)
    # v4: before falling back to "ex-day return = 0", try the Prowess NSE adjustment factor
    # (adjustment_factors.csv, radj_factor multiplies pre-event prices) dated within 3 days.
    # If close ratio / factor is a plausible one-day return (|g - 1| <= thr) it is used.
    adj_g = _factor_adjusted(cfg, d, cr, unadj, thr)
    fixed_by_factor = unadj & np.isfinite(adj_g)
    g = np.where(fixed_by_factor, adj_g, g)
    unadj = unadj & ~fixed_by_factor
    g = np.where(unadj, 1.0, g)
    g = np.where(first, 1.0, g)
    disagree = ~flagged & ~first & ((ret - cr).abs() > 1e-3)
    sel = unadj | disagree | fixed_by_factor
    fixes = d.loc[sel, ["co_code", "company_name", "date", "ex_date_flags",
                        "closing_price", "returns"]].copy()
    fixes["close_ratio"] = cr[sel]
    fixes["rule"] = np.select(
        [unadj[sel], fixed_by_factor[sel], (ret[sel] == 1.0)],
        ["flagged_unadjusted_set_ex_day_return_0", "flagged_unadjusted_used_adj_factor",
         "returns_placeholder_1_used_close_ratio"],
        default="returns_disagree_unflagged_used_close_ratio")
    fixes["gross_return_used"] = g[sel]
    d["g"] = g
    d["adj_close"] = d.groupby("co_code")["g"].cumprod()
    # anchor each index to the last unadjusted close (levels are scale-free; ratios matter)
    lastc = d.groupby("co_code")["closing_price"].transform("last")
    lasta = d.groupby("co_code")["adj_close"].transform("last")
    d["adj_close"] = d["adj_close"] * lastc / lasta
    d["ticker"] = d["co_code"].map(tickers)
    fixes["ticker"] = fixes["co_code"].map(tickers)
    long = pd.DataFrame({
        "date": d["date"], "ticker": d["ticker"], "close": d["closing_price"],
        "adj_close": d["adj_close"], "volume": d["traded_qty"],
        "traded_value": d["traded_value_rs_million"] * 1e6,
        "delisted": False, "delisting_reason": None, "co_code": d["co_code"],
    })
    return long, fixes


def _factor_adjusted(cfg: Config, d: pd.DataFrame, cr: pd.Series, unadj: pd.Series, thr: float) -> np.ndarray:
    """Gross return close_ratio / factor for unadjusted flagged rows with an NSE adjustment factor
    (!= 1) dated within 3 calendar days; NaN where none exists or the result is implausible."""
    out = np.full(len(d), np.nan)
    zips = sorted(glob.glob(str(PROJECT_ROOT / cfg.data.prowess["price_zip_glob"])))
    fac = None
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            if "adjustment_factors.csv" in z.namelist():
                fac = pd.read_csv(io.BytesIO(z.read("adjustment_factors.csv")))
                break
    if fac is None or not unadj.any():
        return out
    fac = fac[(fac["radj_exch"] == "NSE") & (fac["radj_factor"] != 1.0)].copy()
    fac["radjfact_date"] = pd.to_datetime(fac["radjfact_date"])
    rows = d.loc[unadj, ["co_code", "date"]].assign(cr=cr[unadj]).reset_index()
    m = rows.merge(fac.rename(columns={"radjfact_cocode": "co_code"}), on="co_code")
    m = m[(m["date"] - m["radjfact_date"]).abs().dt.days <= 3]
    m["g"] = m["cr"] / m["radj_factor"]
    m = m[(m["g"] - 1).abs() <= thr].sort_values(["index", "radj_factor"]).drop_duplicates("index")
    out[m["index"].to_numpy()] = m["g"].to_numpy()
    return out


@register("prowess")
class ProwessSource(PriceSource):
    survivorship_free = True

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        self._master = None

    @property
    def master(self) -> pd.DataFrame:
        if self._master is None:
            self._master = load_master(self.cfg)
        return self._master

    def _raw(self) -> pd.DataFrame:
        ex = self.cfg.data.prowess["exchange"]
        path = _p(self.cfg, "price_parquet_dir") / f"prices_{ex}.parquet"
        if not path.exists():
            ingest_prices(self.cfg)
        return pd.read_parquet(path, columns=PRICE_COLS)

    def build(self) -> dict[str, pd.DataFrame]:
        """Everything Phase 2 needs: long prices, universe, exits, return-fix log."""
        raw = self._raw()
        raw = raw[raw["date"] >= pd.Timestamp(self.cfg.data.sample_start).date()]
        codes = sorted(raw["co_code"].unique())
        tick = assign_tickers(self.master, codes)
        long, fixes = build_long(self.cfg, raw, tick)
        span = long.groupby("co_code")["date"].agg(first_date="min", last_date="max", n_rows="size")
        exits = classify_exits(self.cfg, span, self.master, long["date"].max())
        exits["ticker"] = exits["co_code"].map(tick)
        m = self.master.set_index("co_code").loc[codes]
        uni = pd.DataFrame({
            "ticker": tick.values, "name": m["company_name"].values,
            "industry": m["co_industry_name"].values, "isin": m["isin_code_equity"].values,
            "in_universe_from": span["first_date"].values,
            "in_universe_to": np.where(exits.set_index("co_code").loc[codes, "exited"],
                                       span["last_date"].values, pd.NaT),
            "co_code": codes, "nse_symbol": m["nse_symbol"].values,
        })
        return {"prices": long, "universe": uni, "exits": exits, "return_fixes": fixes}

    def universe(self) -> pd.DataFrame:
        return pd.read_csv(self.cfg.data.reference_dir / "prowess_universe.csv")

    def prices(self, tickers):  # pragma: no cover - use build()
        raise NotImplementedError("use ProwessSource.build()")

    def benchmark(self) -> pd.DataFrame:
        b = _read_meta(self.cfg, self.cfg.data.prowess["benchmark_file"])
        b["date"] = pd.to_datetime(b["Date"], format="%d %b %Y")
        b = b.sort_values("date").drop_duplicates("date")
        tri = b["TotalReturnsIndex"].astype(float)
        out = pd.DataFrame({"date": b["date"], "ticker": "NIFTY50_TRI", "close": tri, "adj_close": tri,
                            "volume": np.nan, "delisted": False, "delisting_reason": None})
        return out[PRICE_COLUMNS].reset_index(drop=True)


def extend_exited(wide: pd.DataFrame, exits: pd.DataFrame, delta_other: float | None = None,
                  delta_merger: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Delisting returns: after an exited stock's last observed price, hold its value as cash.

    For stock i with last observed price P_L on day L and delisting return delta_i:
        P_t = P_L * (1 + delta_i)   for every calendar day t > L.
    Shumway (1997): omitting delisting returns biases returns up. delta = -1 makes the
    position worthless; delta = 0 pays the last traded price. Returns (extended wide, log).
    """
    w = wide.copy()
    e = exits[exits["exited"] & exits["ticker"].isin(w.columns)].copy()
    if delta_other is not None:
        e.loc[~e["exit_class"].isin(["merger", "voluntary_delisting"]), "delta"] = delta_other
    if delta_merger is not None:
        e.loc[e["exit_class"].isin(["merger", "voluntary_delisting"]), "delta"] = delta_merger
    rows = []
    idx = w.index
    for r in e.itertuples():
        s = w[r.ticker]
        obs = s.dropna()
        if len(obs) == 0:
            continue
        L = obs.index[-1]
        after = idx > L
        if not after.any():
            continue
        val = obs.iloc[-1] * (1.0 + r.delta)
        w.loc[after, r.ticker] = val
        rows.append({"ticker": r.ticker, "last_obs": L, "exit_class": r.exit_class,
                     "delta": r.delta, "days_extended": int(after.sum())})
    return w, pd.DataFrame(rows)
