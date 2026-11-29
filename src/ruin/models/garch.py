"""GARCH(1,1) volatility clustering.

Model (Bollerslev 1986), daily log returns:
    r_t = mu + e_t,  e_t = sigma_t z_t,  z_t ~ N(0,1)  (or Student-t, per config)
    sigma_t^2 = omega + alpha e_{t-1}^2 + beta sigma_{t-1}^2
* alpha: how strongly yesterday's shock raises today's variance.
* beta: how long high variance persists.
* alpha + beta < 1: variance mean-reverts to omega / (1 - alpha - beta).
  Persistence near 1 means volatile spells last months. Losses then bunch
  together, which is exactly what drives multi-day drawdowns to a barrier.
Estimation: quasi-maximum likelihood with the `arch` package, returns scaled x100
(percent) for numerical stability.

Simulation: each path starts from the sample variance and runs a burn-in (config
garch.burn_in days) before t = 0, so the starting volatility state is a draw from
the model's stationary distribution. That matches the empirical design, which
averages over all start dates, calm and turbulent.
"""
from __future__ import annotations

import numpy as np
from arch import arch_model


def fit(r: np.ndarray, innovations: str = "normal") -> dict:
    am = arch_model(np.asarray(r, float) * 100, mean="Constant", vol="GARCH", p=1, q=1,
                    dist="t" if innovations == "t" else "normal", rescale=False)
    res = am.fit(disp="off", show_warning=False)
    p = res.params
    out = {"mu": p["mu"] / 100, "omega": p["omega"] / 1e4, "alpha": p["alpha[1]"],
           "beta": p["beta[1]"], "sample_var": float(np.var(r)), "converged": int(res.convergence_flag == 0)}
    if innovations == "t":
        out["nu"] = p["nu"]
    out["persistence"] = out["alpha"] + out["beta"]
    return {k: float(v) for k, v in out.items()}


def sampler(params: dict, burn_in: int = 500):
    mu, om, al, be = params["mu"], params["omega"], params["alpha"], params["beta"]
    nu = params.get("nu")
    v0 = params["sample_var"]

    def z(rng, n):
        if nu is None:
            return rng.standard_normal(n)
        return rng.standard_t(nu, n) * np.sqrt((nu - 2) / nu)   # unit variance

    def draw(rng: np.random.Generator, n_steps: int, n_paths: int) -> np.ndarray:
        var = np.full(n_paths, v0)
        e = np.zeros(n_paths)
        out = np.empty((n_steps, n_paths))
        for t in range(-burn_in, n_steps):
            var = om + al * e**2 + be * var
            e = np.sqrt(var) * z(rng, n_paths)
            if t >= 0:
                out[t] = mu + e
        return out
    return draw
