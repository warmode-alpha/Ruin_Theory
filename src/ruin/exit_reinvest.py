"""Exit-rule study with proceeds reinvested in an index (Phase 7 extension).

Variants (single stocks, same paths as Test 2):
  cash_nifty_window  exit to cash at 0%, restricted to start dates where the benchmark exists
                     over the whole window - the like-for-like baseline. With the v3 Nifty 50
                     TRI (from 2005-08) this is every start date; v2 (Yahoo ^NSEI) began 2007-09.
  nifty50            exit proceeds reinvested in the benchmark: v3 Nifty 50 Total Returns Index
                     (dividends included); v2 Nifty 50 price index.
  ew_sample          exit proceeds reinvested in an equal-weight, daily-rebalanced index of all
                     sample stocks. v2: survivors only (upper bound). v3: every Prowess stock incl.
                     later-delisted ones (held at their delisting value), but also illiquid stocks
                     that no investor could rebalance daily, so still not investable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, load_config
from .mitigation import exit_rule_study
from .run_log import ExperimentLog, snapshot_run

if __name__ == "__main__":
    cfg = load_config()
    snapshot_run(cfg, "exit_reinvest")
    proc, tdir = cfg.data.processed_dir, PROJECT_ROOT / cfg.outputs["tables_dir"]
    prices = pd.read_parquet(proc / "adj_close_wide.parquet")
    paths = pd.read_parquet(proc / "empirical_stock_paths.parquet")
    b = pd.read_parquet(proc / "benchmark_clean.parquet")["adj_close"]
    nifty = b.reindex(prices.index)
    nifty[nifty.index < b.dropna().index.min()] = np.nan              # no back-fill before the series starts
    ew = (1 + prices.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()

    # cash baseline on the Nifty-available window: reuse the reinvest filter with a flat index
    flat_on_window = nifty.notna().astype(float).replace(0, np.nan)
    out = []
    for name, idx in [("cash_nifty_window", flat_on_window), ("nifty50", nifty), ("ew_sample", ew)]:
        res, _ = exit_rule_study(cfg, prices, paths, reinvest=idx)
        out.append(res.assign(variant=name))
    allv = pd.concat(out, ignore_index=True)
    allv.to_csv(tdir / "exit_rules_reinvest.csv", index=False)
    cols = ["variant", "T", "strategy", "n_starts", "trigger_rate", "ruin90", "term_lt_half", "median_term",
            "d_median_term_vs_hold", "d_median_term_vs_hold_se", "hold_beats_exit_if_trig"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(allv[cols].round(4).to_string(index=False))
    ExperimentLog(cfg).section(
        "Phase 7 Test 2b: exit rules with proceeds reinvested (benchmark index; equal-weight sample "
        "index, not investable; cash baseline on the benchmark window)",
        table=allv[cols].set_index(["variant", "T", "strategy"]), floatfmt=".4f")
