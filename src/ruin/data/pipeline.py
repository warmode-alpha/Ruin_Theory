"""Phase 2 pipeline: download → clean → audit → save (parquet + CSV reports)."""
from __future__ import annotations

import json
import logging

import pandas as pd

from ..config import Config
from ..run_log import ExperimentLog, snapshot_run
from . import nse_reference as nse
from . import yfinance_source  # noqa: F401  (registers the source)
from .base import get_source, validate_prices
from .clean import clean, clean_benchmark
from .survivorship import audit

log = logging.getLogger(__name__)


def download(cfg: Config) -> None:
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
    log.info("downloaded %d tickers, %d failed", prices["ticker"].nunique(), len(failed))


def clean_and_audit(cfg: Config) -> dict:
    snap = snapshot_run(cfg, "data")
    ref, raw_dir, proc = cfg.data.reference_dir, cfg.data.raw_dir, cfg.data.processed_dir
    proc.mkdir(parents=True, exist_ok=True)
    uni = get_source(cfg).universe()
    raw = pd.read_parquet(raw_dir / "prices_raw.parquet")
    failed = json.loads((raw_dir / "download_failed.json").read_text())

    res = clean(raw, failed, uni, cfg)
    res.prices.to_parquet(proc / "prices_clean.parquet", index=False)
    res.adj_close_wide.to_parquet(proc / "adj_close_wide.parquet")
    bench, bench_gaps = clean_benchmark(pd.read_parquet(raw_dir / "benchmark_raw.parquet"),
                                        res.calendar, cfg)
    bench.to_parquet(proc / "benchmark_clean.parquet")

    res.stock_report.to_csv(ref / "stock_report.csv", index=False)
    res.stock_report[res.stock_report["status"] != "included"].to_csv(ref / "exclusions.csv", index=False)
    res.large_moves.to_csv(ref / "large_moves.csv", index=False)
    res.long_gaps.to_csv(ref / "gaps_long.csv", index=False)
    res.invalid_prices.to_csv(ref / "invalid_prices.csv", index=False)

    surv = audit(cfg, uni, failed)
    for k, df in surv.items():
        df.to_csv(ref / f"survivorship_{k}.csv", index=False)

    rep = res.stock_report
    status = rep["status"].value_counts().rename_axis("status").to_frame("n_stocks")
    inc = rep[rep["status"] == "included"]
    summary = {
        "universe_size": len(uni),
        "included": len(inc),
        "calendar_start": str(res.calendar.min().date()),
        "calendar_end": str(res.calendar.max().date()),
        "n_trading_days": len(res.calendar),
        "median_history_years_included": float(inc["history_years"].median()),
        "included_with_10y_history": int((inc["history_years"] >= 10).sum()),
        "included_full_window": int((inc["first_date"] <= res.calendar.min() + pd.Timedelta(days=10)).sum()),
        "ffilled_days_total": int(inc["n_ffilled"].sum()),
        "stocks_with_long_gaps": int((inc["n_long_gaps"] > 0).sum()),
        "large_moves_flagged": int(len(res.large_moves[res.large_moves["status"] == "included"]))
                                if len(res.large_moves) else 0,
        "benchmark_start": str(bench.index.min().date()),
        "benchmark_long_gaps": len(bench_gaps),
    }
    (snap / "data_summary.json").write_text(json.dumps(summary, indent=2))

    elog = ExperimentLog(cfg)
    elog.section("Data: universe and cleaning",
                 text="\n".join(f"- {k}: {v}" for k, v in summary.items()), table=status)
    elog.section("Data: NSE delistings in sample window (survivorship audit)",
                 table=surv["delisted_by_type"].set_index("delisting_type"))
    return {"summary": summary, "status": status, "survivorship": surv, "result": res}
