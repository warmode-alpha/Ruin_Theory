"""Stationary block bootstrap (Politis & Romano 1994): a diagnostic, non-parametric model.

Paths are built by resampling BLOCKS of the unit's own historical daily log
returns. Block lengths are geometric with mean L days, and each block starts
at a random date, wrapping around the end of the sample. Within a block the
real day-to-day sequence is kept, so multi-day persistence (momentum in
crashes, volatility clustering, cross-day dependence) survives in the
simulated paths up to roughly L days. Parametric i.i.d.-daily models lose it.

Drift matching: returns are demeaned and the sample mean nu_hat added back, so
the expected daily log return equals the other models'.

Purpose: if this model closes much of the portfolio gap where the i.i.d. models
fail, serial dependence is the missing ingredient.
"""
from __future__ import annotations

import numpy as np


def sampler(r: np.ndarray, mean_block: int = 63):
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    x = r                                # sample mean already equals nu_hat (drift-matched)
    n = len(x)
    p = 1.0 / mean_block

    def draw(rng: np.random.Generator, n_steps: int, n_paths: int) -> np.ndarray:
        idx = np.empty((n_steps, n_paths), dtype=np.int64)
        idx[0] = rng.integers(0, n, n_paths)
        new = rng.random((n_steps, n_paths)) < p
        starts = rng.integers(0, n, (n_steps, n_paths))
        for t in range(1, n_steps):
            idx[t] = np.where(new[t], starts[t], (idx[t - 1] + 1) % n)
        return x[idx]
    return draw
