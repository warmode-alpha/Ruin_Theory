"""Phase 2 pipeline: download -> snapshot -> clean -> eligibility -> audit -> save."""
from __future__ import annotations

import json
import logging
from datetime import date

import pandas as pd

from ..config import Config
from ..run_log import ExperimentLog, snapshot_run
from . import nse_reference as nse
from . import prowess_source, yfinance_source  # noqa: F401  (register the sources)
from .base import get_source, validate_prices
from .clean import clean, clean_benchmark
from .eligibility import eligibility
from .survivorship import audit

log = logging.getLogger(__name__)


def ingest_prowess(cfg: Config) -> None:
    """Prowess: zipped CSV parts -> parquet -> canonical raw files + reference CSVs.

    Raw Prowess data are licensed, so no snapshot is committed; the zips stay in
    data/raw/prowess/zips (git-ignored) and every derived file is rebuilt from them.
    """
    ref, raw_dir = cfg.data.reference_dir, cfg.data.raw_dir
    counts = prowess_source.ingest_prices(cfg)
    out = prowess_source.ProwessSource(cfg).build()
    validate_prices(out["prices"])
    out["prices"].to_parquet(raw_dir / "prices_raw.parquet", index=False)
    prowess_source.ProwessSource(cfg).benchmark().to_parquet(raw_dir / "benchmark_raw.parquet", index=False)
    (raw_dir / "download_failed.json").write_text("[]")
    out["universe"].to_csv(ref / "prowess_universe.csv", index=False)
    out["exits"].to_csv(ref / "prowess_exits.csv", index=False)
    out["return_fixes"].to_csv(ref / "prowess_return_fixes.csv", index=False)
    log.info("Prowess ingest: rows %s, companies %d, exited %d", counts, len(out["universe"]),
             int(out["exits"]["exited"].sum()))


def download(cfg: Config) -> None:
    if cfg.data.source == "prowess":
        return ingest_prowess(cfg)
    ref, raw_dir = cfg.data.reference_dir, cfg.data.raw_dir
    for key in ["nifty500", "equity_listed", "delisted"]:
        log.info("saved %s", nse.fetch_csv(key, ref))
    src = get_source(cfg)
    uni = src.universe()
    prices, failed = src.prices(uni["ticker"].tolist())
    validate_prices(prices)
    raw_dir.mkdir(parents=True, exist_ok=True)
    prices.to_parquet(raw_dir / "prices_raw.parquet", index=False)
    src.benchmark().to_parquet(raw_dir / "benchmark_raw.parquet", index=False)
    (raw_dir / "download_failed.json").write_text(json.dumps(failed, indent=1))
    save_snapshot(cfg)
    log.info("downloaded %d tickers, %d failed", prices["ticker"].nunique(), len(failed))


def save_snapshot(cfg: Config, stamp: str | None = None) -> None:
    """Commit-able, compressed, dated copy of the raw download (vendors revise history)."""
    stamp = stamp or f"{date.today():%Y%m%d}"
    out = cfg.data.snapshot_dir / stamp
    out.mkdir(parents=True, exist_ok=True)
    for name in ["prices_raw", "benchmark_raw"]:
        pd.read_parquet(cfg.data.raw_dir / f"{name}.parquet").to_parquet(
            out / f"{name}.parquet", compression="zstd", compression_level=19, index=False)
    (out / "download_failed.json").write_text((cfg.data.raw_dir / "download_failed.json").read_text())


def clean_and_audit(cfg: Config, run_audit: bool = True) -> dict:
    snap = snapshot_run(cfg, "data")
    ref, raw_dir, proc = cfg.data.reference_dir, cfg.data.raw_dir, cfg.data.processed_dir
    proc.mkdir(parents=True, exist_ok=True)
    uni = get_source(cfg).universe()
    raw = pd.read_parquet(raw_dir / "prices_raw.parquet")
    failed = json.loads((raw_dir / "download_failed.json").read_text())

    res = clean(raw, failed, uni, cfg)
    res.prices.to_parquet(proc / "prices_clean.parquet", index=False)
    ext_log = None
    if cfg.data.source == "prowess":
        # observed prices only (models, diagnostics) and the delisting-extended matrix
        # used for wealth paths (empirical, mitigation): see prowess_source.extend_exited
        res.adj_close_wide.to_parquet(proc / "adj_close_wide_observed.parquet")
        exits = pd.read_csv(ref / "prowess_exits.csv")
        wide_ext, ext_log = prowess_source.extend_exited(res.adj_close_wide, exits)
        wide_ext.to_parquet(proc / "adj_close_wide.parquet")
        ext_log.to_csv(ref / "prowess_delisting_extensions.csv", index=False)
    else:
        res.adj_close_wide.to_parquet(proc / "adj_close_wide.parquet")
    bench, bench_gaps = clean_benchmark(pd.read_parquet(raw_dir / "benchmark_raw.parquet"),
                                        res.calendar, cfg)
    bench.to_parquet(proc / "benchmark_clean.parquet")

    elig, elig_meta = eligibility(res.prices, res.calendar, cfg)
    elig.to_parquet(proc / "eligibility.parquet", index=False)

    rep = res.stock_report
    rep.to_csv(ref / "stock_report.csv", index=False)
    rep[rep["status"] != "included"].to_csv(ref / "exclusions.csv", index=False)
    res.large_moves.to_csv(ref / "large_moves.csv", index=False)
    res.long_gaps.to_csv(ref / "gaps_long.csv", index=False)
    res.vendor_fixes.to_csv(ref / "vendor_fixes.csv", index=False)
    res.manual_log.to_csv(ref / "corporate_actions_applied.csv", index=False)
    for stale in ["invalid_prices.csv"]:
        (ref / stale).unlink(missing_ok=True)

    elig_summary = (elig.groupby(elig["start_date"].dt.year)
                    .agg(n_listed=("ticker", "size"), n_eligible=("eligible", "sum"))
                    .rename_axis("year"))
    # average per start date within year
    per_start = elig.groupby("start_date").agg(listed=("ticker", "size"), eligible=("eligible", "sum"))
    elig_year = per_start.groupby(per_start.index.year).mean().round(1).rename_axis("year")
    elig_year.to_csv(ref / "eligibility_by_year.csv")
    reasons = elig["reason"].value_counts().rename_axis("reason").to_frame("stock_months")
    del elig_summary

    surv = None
    if cfg.data.source == "prowess":
        surv = prowess_coverage(cfg, rep, ext_log)
        for k, df in surv.items():
            df.to_csv(ref / f"survivorship_{k}.csv", index=False)
    elif run_audit:
        surv = audit(cfg, uni, failed)
        for k, df in surv.items():
            df.to_csv(ref / f"survivorship_{k}.csv", index=False)

    status = rep["status"].value_counts().rename_axis("status").to_frame("n_stocks")
    inc = rep[rep["status"] == "included"]
    fixes = res.vendor_fixes["rule"].value_counts().to_dict()
    summary = {
        "universe_size": len(uni),
        "included_static": len(inc),
        "sample_start": str(res.calendar.min().date()),
        "sample_end": str(res.calendar.max().date()),
        "n_trading_days": len(res.calendar),
        "trading_days_per_calendar_year": round(len(res.calendar) /
            ((res.calendar.max() - res.calendar.min()).days / 365.25), 1),
        "median_observed_years_included": round(float(inc["observed_years"].median()), 2),
        "manual_corrections_applied": int(len(res.manual_log)),
        "vendor_fix_rows": {k: int(v) for k, v in fixes.items()},
        "ffilled_days_total": int(inc["n_ffilled"].sum()),
        "stocks_with_long_gaps": int((inc["n_long_gaps"] > 0).sum()),
        "review_moves_included": int((res.large_moves["status"] == "included").sum())
                                 if len(res.large_moves) else 0,
        "benchmark_start": str(bench.index.min().date()),
        "benchmark_long_gaps": len(bench_gaps),
        "rolling_start_dates": int(elig["start_date"].nunique()),
        "eligible_stock_months": int(elig["eligible"].sum()),
        **elig_meta,
    }
    (snap / "data_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    elog = ExperimentLog(cfg)
    elog.section("Data: universe and cleaning (v2: corrections + point-in-time eligibility)",
                 text="\n".join(f"- {k}: {v}" for k, v in summary.items()), table=status)
    elog.section("Data: eligibility reasons (stock x start-month)", table=reasons)
    elog.section("Data: average listed / eligible stocks per start date, by year", table=elig_year,
                 floatfmt=".1f")
    if surv is not None:
        elog.section("Data: NSE delistings in sample window (survivorship audit)",
                     table=surv["delisted_by_type"].set_index("delisting_type"))
    return {"summary": summary, "status": status, "reasons": reasons, "elig_year": elig_year,
            "result": res, "eligibility": elig}


def prowess_coverage(cfg: Config, report: pd.DataFrame, ext_log: pd.DataFrame | None) -> dict:
    """Survivorship check for the Prowess sample (replaces the Yahoo probe).

    * delisted_by_type: exited stocks in the cleaned sample by exit class and delta;
    * v2_delisted_coverage: the 300 NSE delistings in window that Yahoo lacked (v2 audit
      list survivorship_delisted_in_window.csv) matched to Prowess by NSE symbol.
    """
    ref = cfg.data.reference_dir
    uni = pd.read_csv(ref / "prowess_universe.csv")
    exits = pd.read_csv(ref / "prowess_exits.csv")
    inc = set(report.loc[report["status"] == "included", "ticker"])
    ex = exits[exits["exited"]].assign(in_clean_sample=lambda d: d["ticker"].isin(inc))
    by_type = (ex.groupby("exit_class").agg(n_exited=("ticker", "size"),
                                            n_in_clean_sample=("in_clean_sample", "sum"),
                                            delta=("delta", "first"))
               .reset_index().rename(columns={"exit_class": "delisting_type"}))
    out = {"delisted_by_type": by_type}
    v2 = ref / "survivorship_delisted_in_window.csv"
    if v2.exists():
        d = pd.read_csv(v2)
        if "in_prowess" not in d.columns:      # first run: keep the v2 list, add coverage
            sym = set(uni["nse_symbol"].dropna())
            d["in_prowess"] = d["ticker"].isin(sym)
            d["in_clean_sample"] = d["ticker"].map(
                dict(zip(uni["nse_symbol"], uni["ticker"]))).isin(inc)
            out["delisted_in_window"] = d
    return out
