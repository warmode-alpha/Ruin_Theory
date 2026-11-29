"""Merton (1976) jump-diffusion.

Model, daily log returns:
    r_t = m + s z_t + sum_{k=1}^{N_t} J_k,   N_t ~ Poisson(lam),  J_k ~ N(mu_J, s_J^2)
A normal diffusion plus occasional jumps: on a typical day nothing special
happens, but with probability ~lam per day a discrete shock arrives (earnings
miss, fraud, regulatory action). Large negative mu_J or s_J creates the sudden
gaps that diffusion-only models cannot produce.

Density (a Poisson mixture of normals), truncated at K jumps per day:
    f(r) = sum_{k=0}^{K} e^{-lam} lam^k / k! * phi(r; m + k mu_J, s^2 + k s_J^2)
Estimation: maximum likelihood (L-BFGS-B), started from a threshold split.
Returns beyond ``jump_threshold_sd`` sample SDs are provisionally labelled jumps
to seed (lam, mu_J, s_J), and the rest seed (m, s).
Identification caveat: with few jumps, lam and s_J trade off against each other;
we report the fitted values and the jump share of total variance.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, stats
from scipy.special import gammaln, logsumexp


def _negll(theta, r, K):
    m, log_s, log_lam, mJ, log_sJ = theta
    s2, lam, sJ2 = np.exp(2 * log_s), np.exp(log_lam), np.exp(2 * log_sJ)
    k = np.arange(K + 1)[:, None]
    logp = -lam + k * np.log(lam) - gammaln(k + 1)
    var = s2 + k * sJ2
    ll = logp - 0.5 * np.log(2 * np.pi * var) - (r[None, :] - m - k * mJ) ** 2 / (2 * var)
    return -logsumexp(ll, axis=0).sum()


def fit(r: np.ndarray, jump_threshold_sd: float = 3.0, K: int = 5) -> dict:
    r = np.asarray(r, float)
    mu, sd = r.mean(), r.std()
    jump = np.abs(r - mu) > jump_threshold_sd * sd
    nj = max(int(jump.sum()), 2)
    lam0 = nj / len(r)
    mJ0 = r[jump].mean() if jump.sum() > 0 else 0.0
    sJ0 = r[jump].std() if jump.sum() > 1 else 3 * sd
    x0 = [r[~jump].mean(), np.log(r[~jump].std()), np.log(lam0), mJ0, np.log(max(sJ0, sd))]
    bounds = [(-0.05, 0.05), (np.log(1e-4), np.log(0.5)), (np.log(1e-4), np.log(0.5)),
              (-0.5, 0.5), (np.log(1e-3), np.log(1.0))]
    res = optimize.minimize(_negll, x0, args=(r, K), method="L-BFGS-B", bounds=bounds)
    m, log_s, log_lam, mJ, log_sJ = res.x
    s, lam, sJ = np.exp(log_s), np.exp(log_lam), np.exp(log_sJ)
    jump_var = lam * (sJ**2 + mJ**2)
    return {"m": float(m), "s": float(s), "lam": float(lam), "mu_J": float(mJ), "s_J": float(sJ),
            "jump_var_share": float(jump_var / (s**2 + jump_var)), "converged": int(res.success),
            "loglik": float(-res.fun),
            "loglik_normal": float(stats.norm.logpdf(r, mu, r.std()).sum())}


def sampler(params: dict):
    m, s, lam, mJ, sJ = params["m"], params["s"], params["lam"], params["mu_J"], params["s_J"]

    def draw(rng: np.random.Generator, n_steps: int, n_paths: int) -> np.ndarray:
        n = rng.poisson(lam, (n_steps, n_paths))
        # sum of n normal jumps ~ N(n mu_J, n s_J^2)
        jumps = n * mJ + np.sqrt(n) * sJ * rng.standard_normal((n_steps, n_paths))
        return m + s * rng.standard_normal((n_steps, n_paths)) + jumps
    return draw


def fit_threshold(r: np.ndarray, k: float = 3.0) -> dict:
    """'Rare-crash' Merton calibrated by thresholding instead of maximum likelihood.

    Days with |r - median| > k * robust SD (1.4826 x MAD) are labelled jumps:
      lam  = share of jump days,  (mu_J, s_J) = mean/SD of jump-day returns minus m,
      (m, s) = mean/SD of the remaining days.
    The robust SD is not inflated by the jumps themselves, so this isolates rare,
    large moves, the crash events that MLE on daily data tends to absorb into a
    frequent small-jump component (see fit()).
    """
    r = np.asarray(r, float)
    med = np.median(r)
    rsd = 1.4826 * np.median(np.abs(r - med))
    jump = np.abs(r - med) > k * rsd
    m, s = r[~jump].mean(), r[~jump].std(ddof=1)
    lam = jump.mean()
    j = r[jump] - m
    mJ = float(j.mean()) if jump.sum() else 0.0
    sJ = float(j.std(ddof=1)) if jump.sum() > 1 else 0.0
    jump_var = lam * (sJ**2 + mJ**2)
    return {"m": float(m), "s": float(s), "lam": float(lam), "mu_J": mJ, "s_J": sJ,
            "jump_var_share": float(jump_var / (s**2 + jump_var)), "n_jumps": int(jump.sum())}
