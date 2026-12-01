"""Loaders for the browser-collected public datasets (see data_requests/).

Incoming CSVs go in ``data/external/`` with the file names given in the prompts. Chunked
files that share a prefix (``index_changes_2005_2010.csv``, ``index_changes_2011_2015.csv``,
...) are concatenated. Every loader validates the exact header, parses ISO dates and
numbers, checks enumerations, requires ``source_url``, drops exact duplicates and returns
(frame, issues). Issues are human-readable strings; a non-empty list does not stop the
pipeline, but ``python -m ruin.data.external`` prints them so they can be fixed at source.

Point-in-time products used by the v4/v5 pipeline:
  monthly_cash_rate        RBI 91-day T-bill (monthly mean cut-off yield) before Nov 2011,
                           FRED 3-month interbank after; replaces the constant pre-2011 proxy
  index_members_at         Nifty 50 / Nifty 500 membership at any date, rebuilt backwards
                           from the Nov-2026 list by undoing the published changes
  surveillance_at          ASM / GSM / trade-for-trade status of each stock at a date
  pledge_at                latest promoter-pledge filing known at a date (quarter end
                           + ``lag_days`` reporting lag, so no look-ahead)
Symbols are mapped to Prowess tickers by ISIN first, then by NSE symbol.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT

EXT_DIR = PROJECT_ROOT / "data" / "external"
REF_DIR = PROJECT_ROOT / "data" / "reference"

SCHEMAS = {
    "tbill": {"prefix": "india_tbill_91d",
              "cols": ["auction_date", "cutoff_yield_pct", "cutoff_price", "notified_amount_cr", "source",
                       "source_url", "note"],
              "dates": ["auction_date"], "nums": ["cutoff_yield_pct", "cutoff_price", "notified_amount_cr"],
              "enums": {}, "key": ["auction_date"]},
    "index_changes": {"prefix": "index_changes_",
                      "cols": ["index_name", "effective_date", "announcement_date", "action", "symbol", "company_name",
                               "isin", "reason", "source_url", "note"],
                      "dates": ["effective_date", "announcement_date"], "nums": [],
                      "enums": {"action": {"ADD", "REMOVE"}},
                      "key": ["index_name", "effective_date", "action", "symbol", "company_name"]},
    "index_constituents": {"prefix": "index_constituents_",
                           "cols": ["index_name", "as_of_date", "symbol", "company_name", "isin", "source_url"],
                           "dates": ["as_of_date"], "nums": [], "enums": {}, "key": ["index_name", "as_of_date", "symbol"]},
    "surveillance": {"prefix": "nse_surveillance_",
                     "cols": ["symbol", "company_name", "isin", "measure", "stage", "event", "effective_date",
                              "circular_no", "circular_date", "source_url", "note"],
                     "dates": ["effective_date", "circular_date"], "nums": [],
                     "enums": {"measure": {"ASM_LT", "ASM_ST", "GSM", "T2T"}, "event": {"ENTRY", "EXIT", "IN", "OUT", "STAGE_CHANGE"}},
                     "key": ["symbol", "isin", "measure", "event", "effective_date", "stage"]},
    "pledge": {"prefix": "promoter_pledge_",
               "cols": ["symbol", "isin", "quarter_end", "promoter_holding_pct", "promoter_pledged_pct_of_promoter",
                        "promoter_pledged_pct_of_total", "source", "source_url", "note"],
               "dates": ["quarter_end"],
               "nums": ["promoter_holding_pct", "promoter_pledged_pct_of_promoter", "promoter_pledged_pct_of_total"],
               "enums": {"source": {"NSE_pledge", "NSE_SHP", "BSE_SHP"}}, "key": ["symbol", "quarter_end"]},
}


# ---------------------------------------------------------------------------
# generic loading and validation
# ---------------------------------------------------------------------------
def load(kind: str, ext_dir: Path | None = None) -> tuple[pd.DataFrame, list[str]]:
    sc = SCHEMAS[kind]
    ext_dir = Path(ext_dir or EXT_DIR)
    files = sorted(ext_dir.glob(sc["prefix"] + "*.csv")) if ext_dir.exists() else []
    issues: list[str] = []
    frames = []
    for f in files:
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        d.columns = [c.strip() for c in d.columns]
        if list(d.columns) != sc["cols"]:
            issues.append(f"{f.name}: header {list(d.columns)} != {sc['cols']}")
            missing = [c for c in sc["cols"] if c not in d.columns]
            if missing:
                continue
            d = d[sc["cols"]]
        if kind == "index_constituents" and "index_name" in d and (d["index_name"] == "").all():
            d["index_name"] = f.stem.split("_")[2].upper()
        d["_file"] = f.name
        frames.append(d)
    if not frames:
        return pd.DataFrame(columns=sc["cols"]), issues
    d = pd.concat(frames, ignore_index=True)
    for c in sc["cols"]:
        d[c] = d[c].astype(str).str.strip()
    for c in sc["dates"]:
        raw = d[c]
        d[c] = pd.to_datetime(raw.where(raw != ""), format="%Y-%m-%d", errors="coerce")
        bad = (raw != "") & d[c].isna()
        if bad.any():
            issues.append(f"{c}: {int(bad.sum())} non-ISO dates, e.g. {raw[bad].iloc[0]!r} ({d.loc[bad, '_file'].iloc[0]})")
    for c in sc["nums"]:
        raw = d[c].str.replace(",", "", regex=False).str.rstrip("%")
        d[c] = pd.to_numeric(raw.where(raw != ""), errors="coerce")
        bad = (raw != "") & d[c].isna()
        if bad.any():
            issues.append(f"{c}: {int(bad.sum())} non-numeric values, e.g. {raw[bad].iloc[0]!r}")
    for c, allowed in sc["enums"].items():
        bad = ~d[c].isin(allowed)
        if bad.any():
            issues.append(f"{c}: {int(bad.sum())} values outside {sorted(allowed)}, e.g. {d.loc[bad, c].iloc[0]!r}")
    nourl = d["source_url"] == ""
    if nourl.any():
        issues.append(f"source_url: {int(nourl.sum())} rows without a source")
    if kind == "surveillance":            # 36 rows without a w.e.f. date: use the circular date
        d["effective_date"] = d["effective_date"].fillna(d["circular_date"])
    for c in sc["dates"][:1]:
        if d[c].isna().any():
            issues.append(f"{c}: {int(d[c].isna().sum())} rows without a date dropped")
            d = d[d[c].notna()]
    n0 = len(d)
    d = d.drop_duplicates(subset=[c for c in sc["cols"] if c not in ("note", "source_url")])
    if len(d) < n0:
        issues.append(f"{n0 - len(d)} exact duplicate rows dropped")
    dup = d.duplicated(subset=sc["key"], keep=False)
    if dup.any():
        issues.append(f"{int(dup.sum())} rows share a key {sc['key']} with different values; first kept")
        d = d.drop_duplicates(subset=sc["key"], keep="first")
    return d.reset_index(drop=True), issues


def ticker_map(reference_dir: Path | None = None) -> tuple[dict, dict]:
    """(isin -> ticker, nse_symbol -> ticker) from the Prowess universe."""
    u = pd.read_csv(Path(reference_dir or REF_DIR) / "prowess_universe.csv", dtype=str)
    by_isin = dict(zip(u["isin"].dropna(), u.loc[u["isin"].notna(), "ticker"]))
    by_sym = dict(zip(u["nse_symbol"].dropna(), u.loc[u["nse_symbol"].notna(), "ticker"]))
    return by_isin, by_sym


_DROP = {"ltd", "limited", "the", "co", "company", "corp", "corpn", "corporation", "india", "of", "and", "inc", "pvt"}
_ABBR = {"intl": "international", "mgmt": "management", "inds": "industries", "ind": "industries", "engg": "engineering",
         "fin": "finance", "servs": "services", "svcs": "services", "tech": "technologies", "techno": "technologies",
         "mfg": "manufacturing", "chem": "chemicals", "pharma": "pharmaceuticals", "bk": "bank", "hsg": "housing",
         "infra": "infrastructure", "dev": "development", "elec": "electricals", "prods": "products", "intnl": "international"}


def norm_name(x: str) -> str:
    """Normalise a company name: cut text after 'Ltd.'/'Limited' (releases append the industry), drop
    punctuation and legal words."""
    import re
    x = str(x).lower().replace("&", " and ")
    m = re.search(r"\b(ltd|limited)\b\.?", x)
    if m:
        x = x[: m.end()]
    toks = re.sub(r"[^a-z0-9 ]", " ", x).split()
    out, run = [], ""
    for t in toks:                       # collapse spaced initials: "d l f" -> "dlf"
        if len(t) == 1:
            run += t
            continue
        if run:
            out.append(run)
            run = ""
        out.append(_ABBR.get(t, t))
    if run:
        out.append(run)
    return " ".join(t for t in out if t not in _DROP)


def name_map(reference_dir: Path | None = None) -> dict:
    u = pd.read_csv(Path(reference_dir or REF_DIR) / "prowess_universe.csv", dtype=str)
    out = {}
    for n, t in zip(u["name"], u["ticker"]):
        out.setdefault(norm_name(n), t)
    return out


def match_name(name: str, nm: dict, cutoff: float = 0.92):
    """Exact normalised match, else the closest normalised name with difflib ratio >= cutoff."""
    import difflib
    k = norm_name(name)
    if not k:
        return None
    if k in nm:
        return nm[k]
    c = difflib.get_close_matches(k, nm.keys(), n=1, cutoff=cutoff)
    return nm[c[0]] if c else None


def attach_ticker(d: pd.DataFrame, maps: tuple[dict, dict] | None = None, by_name: bool = False) -> pd.DataFrame:
    by_isin, by_sym = maps or ticker_map()
    t = d["isin"].map(by_isin) if "isin" in d else pd.Series(np.nan, index=d.index)
    t = t.fillna(d["symbol"].map(by_sym))
    if by_name and "symbol" in d:        # historical symbols seen with an ISIN in surveillance circulars
        sv, _ = load("surveillance")
        if len(sv):
            hist = sv[(sv["symbol"] != "") & (sv["isin"] != "")].drop_duplicates("symbol").set_index("symbol")["isin"]
            t = t.fillna(d["symbol"].map(hist).map(by_isin))
    if by_name and "company_name" in d:
        nm = name_map()
        miss = t.isna()
        t[miss] = [match_name(x, nm) for x in d.loc[miss, "company_name"]]
    ident = t.fillna(d["symbol"].where(d["symbol"] != "")).fillna("NAME:" + d.get("company_name", "").map(norm_name))
    return d.assign(ticker=t, id=ident)


# ---------------------------------------------------------------------------
# 1. cash rate
# ---------------------------------------------------------------------------
def tbill_yield(d: pd.DataFrame) -> pd.Series:
    """Cut-off yield in % p.a.; from the price when the yield is missing (91-day, 364-day basis)."""
    from_price = (100 - d["cutoff_price"]) / d["cutoff_price"] * 365 / 91 * 100
    return d["cutoff_yield_pct"].fillna(from_price)


def monthly_cash_rate(fred_csv: Path, tbill: pd.DataFrame | None = None) -> pd.Series:
    """Monthly cash rate in % p.a. (index: month start). FRED where available, else T-bill."""
    f = pd.read_csv(fred_csv, parse_dates=["date"]).set_index("date")["rate_pct"]
    if tbill is None or tbill.empty:
        return f
    y = tbill.assign(y=tbill_yield(tbill)).dropna(subset=["y"])
    m = y.groupby(y["auction_date"].dt.to_period("M").dt.to_timestamp())["y"].mean()
    m = m[m.index < f.index.min()]
    return pd.concat([m, f]).sort_index()


# ---------------------------------------------------------------------------
# 2. index membership
# ---------------------------------------------------------------------------
def index_members_at(changes: pd.DataFrame, anchor: set[str], anchor_date, index_name: str, dates) -> dict:
    """Members of ``index_name`` at each date, by undoing changes after the date from ``anchor``.

    anchor: set of identifiers (ticker or symbol, matching ``changes['id']``) at ``anchor_date``.
    A change effective on day e applies from e onwards, so membership at d undoes every
    change with d < e <= anchor_date.
    """
    c = changes[changes["index_name"].str.upper() == index_name.upper()].sort_values("effective_date", ascending=False)
    out = {}
    for d in sorted(pd.to_datetime(list(dates)), reverse=True):
        mem = set(anchor)
        for _, r in c[(c["effective_date"] > d) & (c["effective_date"] <= pd.Timestamp(anchor_date))].iterrows():
            if r["action"] == "ADD":
                mem.discard(r["id"])
            else:
                mem.add(r["id"])
        out[d] = mem
    return out


def membership_check(members: dict, constituents: pd.DataFrame, index_name: str) -> pd.DataFrame:
    """Compare rebuilt membership with any published snapshot (as_of_date): overlap statistics."""
    rows = []
    s = constituents[constituents["index_name"].str.upper() == index_name.upper()]
    for d, g in s.groupby("as_of_date"):
        near = min(members, key=lambda x: abs(x - d))
        got, want = members[near], set(g["id"])
        rows.append({"as_of_date": d, "rebuilt_date": near, "published": len(want), "rebuilt": len(got),
                     "overlap": len(got & want)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. surveillance
# ---------------------------------------------------------------------------
def surveillance_intervals(d: pd.DataFrame, end=pd.Timestamp("2026-11-30")) -> pd.DataFrame:
    """Events -> intervals (id, measure, stage, start, end); an IN without OUT runs to ``end``."""
    rows = []
    for (i, m), g in d.sort_values("effective_date").groupby(["id", "measure"]):
        cur = None
        for _, r in g.iterrows():
            if r["event"] in ("IN", "ENTRY", "STAGE_CHANGE"):
                if cur is not None:
                    rows.append({**cur, "end": r["effective_date"]})
                cur = {"id": i, "measure": m, "stage": r["stage"], "start": r["effective_date"]}
            elif r["event"] in ("OUT", "EXIT") and cur is not None:
                rows.append({**cur, "end": r["effective_date"]})
                cur = None
        if cur is not None:
            rows.append({**cur, "end": end})
    return pd.DataFrame(rows, columns=["id", "measure", "stage", "start", "end"])


def surveillance_at(intervals: pd.DataFrame, dates, lookback_days: int = 365) -> pd.DataFrame:
    """(date, id) -> asm, gsm, t2t flags in force on that date (start <= date < end), and
    ``any_12m``: under any measure at some point in the ``lookback_days`` before the date."""
    rows = []
    for d in pd.to_datetime(list(dates)):
        lo = d - pd.Timedelta(days=lookback_days)
        a = intervals[(intervals["start"] <= d) & (intervals["end"] > lo)]
        for i, g in a.groupby("id"):
            now = g[g["end"] > d]
            ms = set(now["measure"])
            rows.append({"start_date": d, "id": i, "asm": bool(ms & {"ASM_LT", "ASM_ST"}), "gsm": "GSM" in ms,
                         "t2t": "T2T" in ms, "any_now": bool(ms), "any_12m": True})
    return pd.DataFrame(rows, columns=["start_date", "id", "asm", "gsm", "t2t", "any_now", "any_12m"])


# ---------------------------------------------------------------------------
# 4. promoter pledging
# ---------------------------------------------------------------------------
def pledge_at(d: pd.DataFrame, dates, lag_days: int = 30) -> pd.DataFrame:
    """Latest filing whose quarter end + lag_days <= date (shareholding is due 21 days after quarter end)."""
    x = d.assign(known=d["quarter_end"] + pd.Timedelta(days=lag_days)).sort_values("known")
    q = pd.DataFrame({"start_date": sorted(pd.to_datetime(list(dates)))})
    out = []
    for i, g in x.groupby("id"):
        m = pd.merge_asof(q, g[["known", "quarter_end", "promoter_holding_pct", "promoter_pledged_pct_of_promoter",
                                "promoter_pledged_pct_of_total"]], left_on="start_date", right_on="known")
        m = m[m["known"].notna() & (m["start_date"] - m["quarter_end"] <= pd.Timedelta(days=200))]
        out.append(m.assign(id=i))
    if not out:
        return pd.DataFrame()
    r = pd.concat(out, ignore_index=True)
    # one of the two pledge percentages may be missing: derive it from the promoter holding
    r["pledged_of_total"] = r["promoter_pledged_pct_of_total"].fillna(
        r["promoter_pledged_pct_of_promoter"] * r["promoter_holding_pct"] / 100)
    r["pledged_of_promoter"] = r["promoter_pledged_pct_of_promoter"].fillna(
        r["promoter_pledged_pct_of_total"] / r["promoter_holding_pct"] * 100)
    return r.drop(columns=["known"])


def status(ext_dir: Path | None = None) -> pd.DataFrame:
    rows = []
    for k in SCHEMAS:
        d, iss = load(k, ext_dir)
        rows.append({"dataset": k, "files": d["_file"].nunique() if "_file" in d else 0, "rows": len(d),
                     "issues": "; ".join(iss)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pd.set_option("display.max_colwidth", 200)
    print(status().to_string(index=False))


def pit_membership(starts, chars: pd.DataFrame | None = None, trim_to: dict | None = None):
    """Point-in-time Nifty 50 / Nifty 500 membership at each start date.

    Rebuilt backwards from the Dec-2026 official lists by undoing every published change (temporary
    demerger dummies excluded). Changes are matched to Prowess tickers by ISIN, symbol (current or seen in
    a surveillance circular) and normalised company name. Unmatched changes make the rebuilt set drift
    above the index size further back in time, so the function also returns a trimmed version that keeps
    at most ``trim_to[index]`` members with the best point-in-time market-cap rank (needs ``chars``).
    Returns (long frame start_date, ticker, nifty500_pit, nifty500_pit_trim, nifty50_pit, nifty50_pit_trim;
    diagnostics frame).
    """
    c, _ = load("index_changes")
    c = attach_ticker(c, by_name=True)
    c = c[~c["symbol"].str.upper().str.startswith("DUMMY")]
    k, _ = load("index_constituents")
    k = attach_ticker(k)
    trim_to = trim_to or {"NIFTY 500": 501, "NIFTY 50": 50}
    starts = pd.to_datetime(sorted(set(starts)))
    flags, diag = {}, []
    for idx, col in (("NIFTY 500", "nifty500"), ("NIFTY 50", "nifty50")):
        anchor = set(k.loc[k["index_name"].str.upper() == idx, "id"])
        asof = k.loc[k["index_name"].str.upper() == idx, "as_of_date"].max()
        mem = index_members_at(c, anchor, asof, idx, starts)
        for s in starts:
            m = mem[s]
            tick = {x for x in m if not str(x).startswith("NAME:")}
            keep = tick
            if chars is not None:
                r = chars[(chars["start_date"] == s) & chars["ticker"].isin(tick)].sort_values("mcap_rank")
                keep = set(r["ticker"].head(trim_to[idx]))
            for t in tick:
                flags.setdefault((s, t), {})[f"{col}_pit"] = True
            for t in keep:
                flags.setdefault((s, t), {})[f"{col}_pit_trim"] = True
            diag.append({"index": idx, "start_date": s, "rebuilt": len(m), "matched_tickers": len(tick),
                         "trimmed": len(keep)})
    out = pd.DataFrame([{"start_date": s, "ticker": t, **v} for (s, t), v in flags.items()])
    for col in ("nifty500_pit", "nifty500_pit_trim", "nifty50_pit", "nifty50_pit_trim"):
        out[col] = out.get(col, pd.Series(False, index=out.index)).fillna(False).astype(bool)
    match = c.groupby(c["effective_date"].dt.year)["ticker"].apply(lambda s: s.notna().mean())
    return out, pd.DataFrame(diag), match
