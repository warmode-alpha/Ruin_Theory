"""Out-of-sample multivariate ruin classifier (referee 'what to add' item 5).

Features at start date s (trailing 252 days or point-in-time at s; no look-ahead):
  SD, VaR95, CVaR95, MaxDD, CurDD, NegMom (Phase 7 indicators), Dimson beta,
  log market cap, log median traded value, penny (< Rs 10), SME platform.
Outcome: ruin over (s, s+T].

Real-time protocol: the model used at test date s is fitted only on start dates s' whose
outcome window has closed, s' + 12T months <= s, so the forecaster never uses an outcome it
could not have observed. Testing starts once 36 training start months are available.
The model is an L2-penalised logistic regression (lambda = 1 on standardised features,
Newton-Raphson). AUC is computed within each test date and averaged (Newey-West SE, lag 12T);
the same is done for volatility alone (SD) on the same test dates, and the difference reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..empirical import newey_west_se
from ..mitigation import auc

FEATURES = ["SD", "VaR95", "CVaR95", "MaxDD", "CurDD", "NegMom", "BetaDimson", "log_mcap", "log_tv",
            "penny", "sme"]


def fit_logit(X: np.ndarray, y: np.ndarray, lam: float = 1.0, iters: int = 50) -> np.ndarray:
    A = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(A.shape[1])
    pen = np.full(A.shape[1], lam)
    pen[0] = 0.0
    for _ in range(iters):
        z = np.clip(A @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        g = A.T @ (p - y) + pen * w
        Hm = (A * (p * (1 - p))[:, None]).T @ A + np.diag(pen)
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def oos_logit(panel: pd.DataFrame, barrier_losses, horizons=(1, 3), min_train_starts: int = 36) -> pd.DataFrame:
    rows, coefs = [], []
    for T in horizons:
        gT = panel[panel["T"] == T].dropna(subset=FEATURES)
        starts = np.array(sorted(gT["start_date"].unique()))
        for b in barrier_losses:
            y = f"hit_{b:.2f}"
            res = []
            for s in starts:
                train_cut = pd.Timestamp(s) - pd.DateOffset(months=12 * T)
                tr = gT[gT["start_date"] <= train_cut]
                if tr["start_date"].nunique() < min_train_starts or tr[y].nunique() < 2:
                    continue
                te = gT[gT["start_date"] == s]
                if te[y].nunique() < 2:
                    continue
                mu, sd = tr[FEATURES].mean(), tr[FEATURES].std().replace(0, 1)
                w = fit_logit(((tr[FEATURES] - mu) / sd).to_numpy(float), tr[y].to_numpy(float))
                sc = np.column_stack([np.ones(len(te)), ((te[FEATURES] - mu) / sd).to_numpy(float)]) @ w
                res.append((s, auc(sc, te[y].to_numpy()), auc(te["SD"].to_numpy(float), te[y].to_numpy())))
                last_w = w
            if not res:
                continue
            a = np.array([[r[1], r[2]] for r in res])
            d = a[:, 0] - a[:, 1]
            rows.append({"T": T, "barrier_loss": b, "AUC_logit": a[:, 0].mean(), "AUC_logit_se": newey_west_se(a[:, 0], 12 * T),
                         "AUC_SD": a[:, 1].mean(), "diff": d.mean(), "diff_se": newey_west_se(d, 12 * T),
                         "n_test_starts": len(res), "first_test": pd.Timestamp(res[0][0]).date()})
            coefs.append(pd.Series(last_w[1:], index=FEATURES, name=f"T{T}_b{b:.2f}"))
    return pd.DataFrame(rows), (pd.concat(coefs, axis=1) if coefs else pd.DataFrame())
