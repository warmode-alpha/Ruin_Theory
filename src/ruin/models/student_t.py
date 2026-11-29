"""Student-t i.i.d. log returns (fat tails, no volatility clustering).

Model: r_t = m + s * T_t,  T_t ~ Student-t with df degrees of freedom.
* df controls tail heaviness. As df -> inf this is the normal (GBM). With df = 3-5,
  typical for daily stock returns, the probability of a 5-sigma day is orders of
  magnitude larger than under the normal.
* Variance = s^2 df / (df - 2) for df > 2; infinite for df <= 2.
Estimation: maximum likelihood (scipy.stats.t.fit) for (df, m, s).
Returns stay independent across days, so a run of bad days is no more likely
than under GBM. Only single-day shocks are fatter.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def fit(r: np.ndarray) -> dict:
    df, loc, scale = stats.t.fit(np.asarray(r, float))
    return {"df": float(df), "loc": float(loc), "scale": float(scale)}


def sampler(params: dict):
    df, m, s = params["df"], params["loc"], params["scale"]

    def draw(rng: np.random.Generator, n_steps: int, n_paths: int) -> np.ndarray:
        return m + s * rng.standard_t(df, size=(n_steps, n_paths))
    return draw
