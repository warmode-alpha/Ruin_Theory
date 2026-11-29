"""Reproducible random-number streams.

One master seed (config.seed) spawns an independent, named child stream for
each task (e.g. "portfolio_draws", "mc_gbm", "mc_garch"). Benefits:
  * re-running any single task gives identical numbers;
  * adding a new task never shifts the random numbers of existing ones;
  * streams are statistically independent (numpy SeedSequence guarantees this).
"""
from __future__ import annotations

import hashlib

import numpy as np


def _key_to_int(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")


def get_rng(master_seed: int, *keys: str | int) -> np.random.Generator:
    """Return a Generator uniquely determined by (master_seed, *keys)."""
    entropy = [master_seed] + [_key_to_int(str(k)) for k in keys]
    return np.random.default_rng(np.random.SeedSequence(entropy))
