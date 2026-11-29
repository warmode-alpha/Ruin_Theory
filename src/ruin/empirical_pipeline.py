"""Run Phase 3 end to end and write tables + experimental log."""
from __future__ import annotations

import json
import time

import pandas as pd

from .config import PROJECT_ROOT, Config
from .empirical import per_start_shares, run, summarise
from .run_log import ExperimentLog, snapshot_run


def main(cfg: Config) -> pd.DataFrame:
    t0 = time.time()
    snap = snapshot_run(cfg, "empirical")
    proc = cfg.data.processed_dir
    prices = pd.read_parquet(proc / "adj_close_wide.parquet")
    elig = pd.read_parquet(proc / "eligibility.parquet")

    stock, port = run(cfg, prices, elig)
    stock.to_parquet(proc / "empirical_stock_paths.parquet", index=False)
    port.to_parquet(proc / "empirical_portfolio_starts.parquet", index=False)
    shares = per_start_shares(stock, port, cfg.ruin.barrier_losses)
    shares.to_parquet(proc / "empirical_per_start.parquet", index=False)
    summ = summarise(shares, prices.index)

    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"]
    tdir.mkdir(parents=True, exist_ok=True)
    summ.to_csv(tdir / "empirical_pruin.csv", index=False)
    wide = summ.pivot_table(index=["barrier_loss", "T"], columns="n", values="p_ruin")
    wide.to_csv(tdir / "empirical_pruin_grid.csv")

    # sensitivity: drop start dates in 2007-2008 (global financial crisis)
    gfc = shares["start_date"].between("2007-01-01", "2008-12-31")
    summ_ex = summarise(shares[~gfc], prices.index)
    summ_ex.to_csv(tdir / "empirical_pruin_ex_gfc.csv", index=False)
    wide_ex = summ_ex.pivot_table(index=["barrier_loss", "T"], columns="n", values="p_ruin")

    # per-stock P(ruin): share of start dates on which the stock hit the barrier
    by_stock = (stock.groupby(["ticker", "T"])[[c for c in stock.columns if c.startswith("hit_")]]
                .mean().reset_index())
    by_stock.to_csv(tdir / "empirical_pruin_by_stock.csv", index=False)

    (snap / "runtime.json").write_text(json.dumps({"seconds": round(time.time() - t0, 1)}))
    elog = ExperimentLog(cfg)
    show = summ[["barrier_loss", "T", "n", "p_ruin", "se_hac", "p_terminal", "n_start_dates",
                 "n_paths", "n_indep_windows"]].set_index(["barrier_loss", "T", "n"])
    elog.section("Empirical P(ruin): first passage, by barrier x horizon x portfolio size",
                 text=("p_ruin = mean over monthly start dates of the share of paths hitting the "
                       "barrier within T (daily closes). se_hac = Newey-West SE (lag 12T months). "
                       "p_terminal = share ending below the barrier at T. Size 1 = all eligible "
                       f"stocks; sizes >1 = {cfg.portfolios.n_draws} random equal-weight "
                       "buy-and-hold portfolios per start date. Survivors only: lower bound."),
                 table=show)
    elog.section("Empirical P(ruin) grid (rows: barrier loss, horizon; columns: portfolio size)",
                 table=wide)
    elog.section("Sensitivity: empirical P(ruin) excluding 2007-2008 start dates", table=wide_ex)
    return summ
