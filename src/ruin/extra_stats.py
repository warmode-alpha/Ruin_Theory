"""Supplementary statistics for the paper, written to the experimental log:
what happens AFTER a single stock hits the 90% barrier (recovery), and how many
distinct stocks account for 90% ruin events. Single stocks, T = 10y, same
start-date/eligibility design as Phase 3."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import load_config
from .run_log import ExperimentLog

if __name__ == "__main__":
    cfg = load_config()
    proc = cfg.data.processed_dir
    w = pd.read_parquet(proc / "adj_close_wide.parquet")
    paths = pd.read_parquet(proc / "empirical_stock_paths.parquet")
    P, cal, col = w.to_numpy(), w.index, {t: i for i, t in enumerate(w.columns)}
    rows = []
    for T in (5, 10):
        H = cfg.ruin.horizon_days(T)
        x = paths[paths["T"] == T]
        for s, g in x.groupby("start_date"):
            i0 = cal.get_loc(s)
            js = [col[t] for t in g["ticker"]]
            R = pd.DataFrame(P[i0:i0 + H + 1, js] / P[i0, js]).ffill().to_numpy()
            for k, t in enumerate(g["ticker"]):
                rows.append((T, t, R[1:, k].min(), R[-1, k]))
    d = pd.DataFrame(rows, columns=["T", "ticker", "min", "end"])
    out = []
    for T, g in d.groupby("T"):
        h = g[g["min"] <= 0.1]
        out.append({"T": T, "paths": len(g), "hit_90": len(h), "distinct_stocks_hit": h["ticker"].nunique(),
                    "stocks_in_sample": g["ticker"].nunique(),
                    "share_hitters_end_ge_1": (h["end"] >= 1).mean(), "share_hitters_end_ge_0.5": (h["end"] >= 0.5).mean(),
                    "share_hitters_end_lt_0.5": (h["end"] < 0.5).mean(), "median_end_hitters": h["end"].median()})
    tab = pd.DataFrame(out).set_index("T")
    tab.to_csv("outputs/tables/recovery_after_90pct.csv")
    print(tab.round(3).to_string())
    top = d[(d["T"] == 10) & (d["min"] <= 0.1)]["ticker"].value_counts().head(8)
    ExperimentLog(cfg).section("Supplement: single stocks after hitting the 90% barrier (recovery by horizon end)",
                               text="Most frequent 10y 90%-ruin stocks (path counts): " + ", ".join(f"{k} ({v})" for k, v in top.items()),
                               table=tab, floatfmt=".3f")
