"""Run Phase 7 (Tests 1 and 2) and write tables + experimental log."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, load_config
from .mitigation import exit_rule_study, indicator_panel, score_indicators
from .run_log import ExperimentLog, snapshot_run

if __name__ == "__main__":
    cfg = load_config()
    snapshot_run(cfg, "mitigation")
    proc, tdir = cfg.data.processed_dir, PROJECT_ROOT / cfg.outputs["tables_dir"]
    prices = pd.read_parquet(proc / "adj_close_wide.parquet")
    b = pd.read_parquet(proc / "benchmark_clean.parquet")
    bench = b["adj_close"].where(~b["ffilled"])
    paths = pd.read_parquet(proc / "empirical_stock_paths.parquet")

    panel = indicator_panel(cfg, prices, bench, paths)
    panel.to_parquet(proc / "oos_indicator_panel.parquet", index=False)
    auc_t, q_t = score_indicators(panel, cfg.ruin.barrier_losses)
    auc_t.to_csv(tdir / "oos_indicator_auc.csv", index=False)
    q_t.to_csv(tdir / "oos_indicator_quintiles.csv", index=False)

    ex, ex_ps = exit_rule_study(cfg, prices, paths)
    ex.to_csv(tdir / "exit_rules.csv", index=False)
    ex_ps.to_parquet(proc / "exit_rules_per_start.parquet", index=False)

    g = auc_t.pivot_table(index=["barrier_loss", "T"], columns="indicator", values="AUC")
    print(g.round(3).to_string())
    print(q_t[["barrier_loss", "T", "indicator", "Q1", "Q5", "Q5_minus_Q1", "Q5_minus_Q1_se"]].round(4).to_string(index=False))
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(ex.round(4).to_string(index=False))

    elog = ExperimentLog(cfg)
    elog.section("Phase 7 Test 1: out-of-sample indicator AUC (trailing 252-day indicators at each start date; "
                 "outcome = ruin after the start date; 0.5 = no skill)", table=g, floatfmt=".3f")
    elog.section("Phase 7 Test 1: AUC standard errors (Newey-West, lag 12T)",
                 table=auc_t.pivot_table(index=["barrier_loss", "T"], columns="indicator", values="AUC_se"), floatfmt=".3f")
    elog.section("Phase 7 Test 1: P(ruin) by out-of-sample indicator quintile (Q5 = riskiest)",
                 table=q_t.set_index(["barrier_loss", "T", "indicator"])[["Q1", "Q2", "Q3", "Q4", "Q5", "Q5_minus_Q1",
                                                                         "Q5_minus_Q1_se", "n_starts"]], floatfmt=".4f")
    elog.section("Phase 7 Test 2: exit rules vs buy-and-hold, single stocks (exit to cash at 0%)",
                 table=ex.set_index(["T", "strategy"]), floatfmt=".4f")
