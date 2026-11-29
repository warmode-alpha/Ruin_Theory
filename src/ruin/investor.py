"""Investor wealth dynamics.

Phase 1 implements the baseline investor: lump sum, buy-and-hold, no
withdrawals, no leverage. The wealth path is

    W_t = W_0 * sum_i w_i * P_{i,t} / P_{i,0}

with equal initial weights w_i = 1/n. Because there is no rebalancing, the
effective weights drift with relative performance (true buy-and-hold).

Extension points (deliberately kept in one function so models and empirical
paths share identical wealth logic):
  * withdrawals: subtract c * W_0 / periods_per_year each period;
  * leverage L:  W_t depends on L * asset return minus financing cost.
Both are rejected by config validation until implemented and tested.
"""
from __future__ import annotations

import numpy as np

from .config import InvestorCfg


def wealth_paths(price_relatives: np.ndarray, investor: InvestorCfg) -> np.ndarray:
    """Portfolio wealth from per-asset gross price relatives.

    Parameters
    ----------
    price_relatives : array (..., n_steps + 1, n_assets)
        P_{i,t} / P_{i,0}; first row along the time axis must equal 1.
    investor : InvestorCfg

    Returns
    -------
    array (..., n_steps + 1) of wealth, starting at investor.initial_wealth.
    """
    if investor.withdrawal_rate_annual != 0.0 or investor.leverage != 1.0:
        raise NotImplementedError("withdrawals/leverage not yet implemented")
    n_assets = price_relatives.shape[-1]
    weights = np.full(n_assets, 1.0 / n_assets)
    return investor.initial_wealth * (price_relatives @ weights)
