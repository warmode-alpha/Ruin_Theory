"""Empirical P(ruin) for extra portfolio sizes (2,4,7,15,20,30), used only to
draw the 'P(ruin) vs number of stocks' curve. Same design as Phase 3."""
from __future__ import annotations

import logging

import pandas as pd

from .config import load_config
from .empirical import per_start_shares, run, summarise

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    cfg = load_config()
    proc = cfg.data.processed_dir
    prices = pd.read_parquet(proc / "adj_close_wide.parquet")
    elig = pd.read_parquet(proc / "eligibility.parquet")
    stock, port = run(cfg, prices, elig, sizes=[2, 4, 7, 15, 20, 30])
    shares = per_start_shares(stock.iloc[0:0], port, cfg.ruin.barrier_losses)
    summ = summarise(shares, prices.index)
    shares.to_parquet(proc / "empirical_per_start_extended.parquet", index=False)
    summ.to_csv("outputs/tables/empirical_pruin_extended_sizes.csv", index=False)
    print(summ.pivot_table(index=["barrier_loss", "T"], columns="n", values="p_ruin").round(4))
