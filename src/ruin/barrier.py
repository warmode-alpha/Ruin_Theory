"""First-passage (barrier-hitting) logic shared by the empirical and model sides.

Math
----
Let W_t be wealth with W_0 = 1, observed at daily closes t = 0, 1, ..., H.
For a barrier level b in (0, 1), the first-passage time is

    tau_b = min{ t >= 1 : W_t <= b }        (tau_b = inf if never)

and ruin within horizon T (H_T days) is the event {tau_b <= H_T}. Equivalently,

    ruin_T  <=>  m_{H_T} <= b,   where  m_h = min_{1<=t<=h} W_t   (running minimum).

The running minimum is non-increasing in h, so ONE pass over the longest
horizon gives the answer for every shorter horizon: read m at each H_T.

This differs from the terminal criterion W_{H_T} <= b, which misses paths that
dip below the barrier and later recover. Since {W_T <= b} is a subset of
{tau_b <= T}, P(terminal) <= P(first passage) always holds.

Missing observations (NaN) are skipped: ruin can only be detected on days with
a price (config ``long_gap_policy: barrier_on_observed_days``). ``np.fmin``
ignores NaN, so the running minimum just carries over a gap.

Discrete monitoring: checking only daily closes misses intraday breaches, so
these estimates are (slightly) conservative relative to continuous monitoring.
"""
from __future__ import annotations

import numpy as np


def running_min(wealth: np.ndarray, axis: int = 0) -> np.ndarray:
    """NaN-skipping running minimum along ``axis``. Leading NaNs stay NaN."""
    return np.fmin.accumulate(wealth, axis=axis)


def hits_by_horizon(wealth: np.ndarray, levels, horizons, axis: int = 0) -> np.ndarray:
    """Ruin indicators for every (barrier, horizon).

    Parameters
    ----------
    wealth : array with time along ``axis`` (index 0 = start, W_0 = 1), NaN = unobserved
    levels : barrier wealth levels b (e.g. 0.5 for a 50% loss)
    horizons : horizon lengths in steps (each <= wealth.shape[axis] - 1)

    Returns
    -------
    bool array of shape (len(levels), len(horizons), *other_dims)
    """
    w = np.moveaxis(np.asarray(wealth, float), axis, 0)
    m = running_min(w[1:], axis=0)               # min over t = 1..h  (t = 0 excluded)
    out = np.empty((len(levels), len(horizons)) + w.shape[1:], bool)
    for j, h in enumerate(horizons):
        if h < 1 or h > w.shape[0] - 1:
            raise ValueError(f"horizon {h} outside path length {w.shape[0] - 1}")
        mh = m[h - 1]
        for i, b in enumerate(levels):
            out[i, j] = mh <= b                  # NaN (never observed) -> False
    return out


def first_passage_time(wealth: np.ndarray, level: float, axis: int = 0) -> np.ndarray:
    """First step t >= 1 with W_t <= level; -1 if never. NaN days are ignored."""
    w = np.moveaxis(np.asarray(wealth, float), axis, 0)[1:]
    below = w <= level
    t = np.argmax(below, axis=0) + 1
    return np.where(below.any(axis=0), t, -1)


def terminal_below(wealth: np.ndarray, levels, horizons, axis: int = 0) -> np.ndarray:
    """Terminal criterion W_{H} <= b (for contrast with first passage).

    If W_H is unobserved, the last observed value at or before H is used.
    """
    w = np.moveaxis(np.asarray(wealth, float), axis, 0)
    out = np.empty((len(levels), len(horizons)) + w.shape[1:], bool)
    for j, h in enumerate(horizons):
        seg = w[: h + 1]
        idx = np.where(np.isfinite(seg), np.arange(h + 1).reshape((-1,) + (1,) * (seg.ndim - 1)), -1)
        last = np.take_along_axis(seg, idx.max(axis=0, keepdims=True), axis=0)[0]
        for i, b in enumerate(levels):
            out[i, j] = last <= b
    return out
