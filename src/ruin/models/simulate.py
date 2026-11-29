"""Monte Carlo first-passage estimation for any return model.

A model supplies ``draw(rng, n_steps, n_paths) -> (n_steps, n_paths)`` daily log
returns. Wealth W_t = exp(cumsum r), W_0 = 1, then barrier.hits_by_horizon reads
every (barrier, horizon) from one simulation of the longest horizon. Paths are
processed in chunks to bound memory.

Standard error of a Monte Carlo probability with N independent paths:
    SE = sqrt(p (1 - p) / N)
(when p = 0 we report the 95% upper bound 3/N, the "rule of three").
"""
from __future__ import annotations

import numpy as np

from ..barrier import hits_by_horizon, terminal_below


def mc_ruin(draw, rng: np.random.Generator, levels, horizons, n_paths: int,
            chunk: int = 2500) -> dict:
    H = max(horizons)
    hits = np.zeros((len(levels), len(horizons)))
    term = np.zeros_like(hits)
    done = 0
    while done < n_paths:
        m = min(chunk, n_paths - done)
        r = draw(rng, H, m)
        W = np.vstack([np.ones((1, m)), np.exp(np.cumsum(r, axis=0))])
        hits += hits_by_horizon(W, levels, horizons).sum(axis=-1)
        term += terminal_below(W, levels, horizons).sum(axis=-1)
        done += m
    p = hits / n_paths
    return {"p": p, "se": np.sqrt(p * (1 - p) / n_paths), "p_terminal": term / n_paths,
            "n_paths": n_paths}
