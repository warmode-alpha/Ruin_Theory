"""Geometric Brownian motion (GBM): the analytical benchmark.

Model
-----
dS/S = mu dt + sigma dW  =>  X_t = ln(S_t/S_0) = nu t + sigma W_t,  nu = mu - sigma^2/2.
Daily log returns are i.i.d. N(nu, sigma^2) (t measured in trading days).
Estimation: nu_hat = mean of daily log returns, sigma_hat = their standard deviation.

First passage (reflection principle for Brownian motion with drift)
--------------------------------------------------------------------
Ruin at level b in (0,1) means X_t <= a with a = ln b < 0. For continuous monitoring
over [0, H]:

    P(min_{0<=t<=H} X_t <= a) = Phi((a - nu H) / (sigma sqrt H))
                               + exp(2 nu a / sigma^2) * Phi((a + nu H) / (sigma sqrt H))

Intuition: the first term is the probability of ending below a; the second
adds the paths that crossed a and came back up. For nu = 0 the reflection
principle gives exactly twice the terminal probability: 2 Phi(a / (sigma sqrt H)).
As H -> inf with nu > 0 the probability tends to exp(2 nu a / sigma^2) = b^(2 nu / sigma^2) < 1:
a positive-drift investor may never be ruined.

Discrete monitoring correction (Broadie, Glasserman & Kou 1997)
----------------------------------------------------------------
Our empirical and simulated paths are checked only at daily closes, which misses
crossings between observations, so the continuous formula overstates the daily-
monitored probability. The correction shifts the barrier away from the start:
    a_disc = a - beta * sigma * sqrt(dt),  beta = -zeta(1/2)/sqrt(2 pi) ~= 0.5826
with dt = 1 day. We report both versions. The daily-step Monte Carlo should match
the corrected one, which is the sanity check.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

BGK_BETA = 0.5826


def fit(r: np.ndarray) -> dict:
    r = np.asarray(r, float)
    return {"nu": float(r.mean()), "sigma": float(r.std(ddof=1)), "n_obs": int(len(r))}


def first_passage_prob(nu: float, sigma: float, b: float, H: float, discrete: bool = False) -> float:
    """P(ruin at level b within H steps) under GBM. ``discrete`` applies the BGK correction."""
    if not (0 < b < 1):
        raise ValueError("b must be in (0,1)")
    a = np.log(b)
    if discrete:
        a = a - BGK_BETA * sigma
    sH = sigma * np.sqrt(H)
    t1 = norm.cdf((a - nu * H) / sH)
    # exp(2 nu a / sigma^2) * Phi(...) computed in logs for numerical stability
    log_w = 2 * nu * a / sigma**2
    t2 = np.exp(log_w + norm.logcdf((a + nu * H) / sH))
    return float(min(1.0, t1 + t2))


def sampler(params: dict):
    nu, s = params["nu"], params["sigma"]

    def draw(rng: np.random.Generator, n_steps: int, n_paths: int) -> np.ndarray:
        return nu + s * rng.standard_normal((n_steps, n_paths))
    return draw
