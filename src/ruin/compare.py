"""Phase 5: model vs empirical comparison, risk-measure rankings, diagnostics.

1. Model / empirical ratios
   ratio = p_model / p_emp, with a 95% interval from the delta method on logs:
       var(ln ratio) ~= (se_model/p_model)^2 + (se_emp/p_emp)^2
   se_emp is the Newey-West SE (Phase 3); se_model is the Monte Carlo SE for
   stocks and the between-portfolio SE for portfolios. Cells with p_emp = 0 have
   no finite ratio and are reported as differences only (model - empirical, pp).

2. Risk measures per stock (full cleaned history, daily log returns r_t):
   SD        annualised standard deviation, sd(r) * sqrt(252)
   Beta      cov(r_i, r_m) / var(r_m), r_m = Nifty 50 log return (overlap from 2007-09)
   VaR95     -5th percentile of daily simple returns (historical, positive = loss)
   CVaR95    -mean of daily simple returns at or below the 5th percentile
   MaxDD     1 - min_t P_t / max_{s<=t} P_s over the full history
   P(ruin)   share of the stock's start dates on which it hit barrier b within T
   Rankings are compared with Spearman's rank correlation rho, computed for each
   (b, T) over stocks with at least ``min_starts`` start dates.

3. Diagnostics for why portfolio models fail
   a. average pairwise correlation of daily returns, computed by calendar month;
   b. variance ratio VR(q) = Var(q-day log return) / (q * Var(1-day)), using overlapping
      q-day sums. i.i.d. daily models imply VR = 1. VR > 1 means losses persist
      across days, so multi-day drawdowns are deeper than a daily-i.i.d. model allows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# 1. ratios
# ---------------------------------------------------------------------------
def ratio_table(emp: pd.DataFrame, model: pd.DataFrame) -> pd.DataFrame:
    e = emp.set_index(["barrier_loss", "T", "n"])[["p_ruin", "se_hac"]]
    rows = []
    for _, m in model.iterrows():
        k = (m["barrier_loss"], m["T"], m["n"])
        if k not in e.index:
            continue
        pe, se_e = e.loc[k, "p_ruin"], e.loc[k, "se_hac"]
        pm = m["p_model"]
        se_m = m["se_between"] if pd.notna(m["se_between"]) else m["se_mc"]
        row = {"barrier_loss": k[0], "T": k[1], "n": k[2], "model": m["model"],
               "p_emp": pe, "se_emp": se_e, "p_model": pm, "se_model": se_m,
               "diff_pp": (pm - pe) * 100}
        if pe > 0 and pm > 0:
            r = pm / pe
            s = np.sqrt((se_m / pm) ** 2 + (se_e / pe) ** 2)
            row.update(ratio=r, ratio_lo=r * np.exp(-1.96 * s), ratio_hi=r * np.exp(1.96 * s))
        else:
            row.update(ratio=np.nan, ratio_lo=np.nan, ratio_hi=np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_stock_model(stock_model: pd.DataFrame, paths: pd.DataFrame, exclude=None) -> pd.DataFrame:
    """Size-1 model P(ruin) with empirical start-date weights (optionally excluding dates)."""
    p = paths[["start_date", "T", "ticker"]]
    if exclude is not None:
        p = p[~p["start_date"].between(*exclude)]
    m = p.merge(stock_model.rename(columns={"key": "ticker"}), on=["T", "ticker"])
    g = m.groupby(["model", "barrier_loss", "T", "start_date"]).agg(p=("p", "mean"),
                                                                    v=("se", lambda x: (x**2).sum() / len(x) ** 2))
    g = g.groupby(["model", "barrier_loss", "T"]).agg(p_model=("p", "mean"), v=("v", "mean"), k=("p", "size"))
    g["se_mc"] = np.sqrt(g["v"] / g["k"])
    return g.reset_index().assign(n=1, se_between=np.nan)[["model", "barrier_loss", "T", "n", "p_model",
                                                           "se_mc", "se_between"]]


def aggregate_portfolio_model(port: pd.DataFrame) -> pd.DataFrame:
    g = port.groupby(["model", "barrier_loss", "T", "n"])
    return g.apply(lambda x: pd.Series({
        "p_model": x["p"].mean(), "se_mc": np.sqrt((x["se"] ** 2).sum()) / len(x),
        "se_between": x["p"].std(ddof=1) / np.sqrt(len(x))}), include_groups=False).reset_index()


# ---------------------------------------------------------------------------
# 2. risk measures and rank correlations
# ---------------------------------------------------------------------------
def risk_measures(R: pd.DataFrame, prices: pd.DataFrame, bench_r: pd.Series, tdy: int = 252) -> pd.DataFrame:
    out = []
    simple = np.expm1(R)
    for t in R.columns:
        r = R[t].dropna()
        s = simple[t].dropna()
        q = s.quantile(0.05)
        both = pd.concat([R[t], bench_r], axis=1, keys=["i", "m"]).dropna()
        beta = both["i"].cov(both["m"]) / both["m"].var() if len(both) > 250 else np.nan
        p = prices[t].dropna()
        mdd = 1 - (p / p.cummax()).min()
        out.append({"ticker": t, "SD": r.std() * np.sqrt(tdy), "Beta": beta, "VaR95": -q,
                    "CVaR95": -s[s <= q].mean(), "MaxDD": mdd, "n_returns": len(r),
                    "beta_obs": len(both)})
    return pd.DataFrame(out).set_index("ticker")


def ruin_by_stock(paths: pd.DataFrame, min_starts: int = 12) -> pd.DataFrame:
    hit = [c for c in paths.columns if c.startswith("hit_")]
    g = paths.groupby(["ticker", "T"])
    df = g[hit].mean()
    df["n_starts"] = g.size()
    return df[df["n_starts"] >= min_starts].reset_index()


def spearman_table(meas: pd.DataFrame, ruin: pd.DataFrame, extra: dict | None = None) -> pd.DataFrame:
    rows = []
    hit = [c for c in ruin.columns if c.startswith("hit_")]
    for T, g in ruin.groupby("T"):
        d = g.set_index("ticker").join(meas, how="inner")
        if extra:
            for name, s in extra.items():
                d = d.join(s.xs(T, level="T").rename(name), how="left")
        for h in hit:
            for col in list(meas.columns.drop(["n_returns", "beta_obs"])) + list(extra or {}):
                x = d[[col, h]].dropna()
                if x[h].nunique() < 2:
                    continue
                rho, pv = stats.spearmanr(x[col], x[h])
                rows.append({"T": T, "barrier_loss": float(h.split("_")[1]), "measure": col,
                             "rho": rho, "p_value": pv, "n_stocks": len(x)})
    return pd.DataFrame(rows)


def disagreements(meas: pd.DataFrame, ruin: pd.DataFrame, T: int, b: str, top: float = 0.2,
                  low: float = 0.4) -> pd.DataFrame:
    """Stocks in the top `top` share by P(ruin) but in the bottom `low` share by a measure."""
    d = ruin[ruin["T"] == T].set_index("ticker")[[f"hit_{b}"]].join(meas, how="inner")
    rk = d.rank(pct=True)
    hi = rk[f"hit_{b}"] >= 1 - top
    rows = []
    for col in ["SD", "Beta", "VaR95", "CVaR95", "MaxDD"]:
        sel = d[hi & (rk[col] <= low)]
        rows.append({"measure": col, "n_high_ruin": int(hi.sum()), "n_ranked_low_risk": len(sel),
                     "examples": ", ".join(sel.sort_values(f"hit_{b}", ascending=False).index[:6])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. diagnostics
# ---------------------------------------------------------------------------
def monthly_avg_correlation(R: pd.DataFrame, min_obs: int = 15, min_stocks: int = 30) -> pd.Series:
    out = {}
    for (y, m), g in R.groupby([R.index.year, R.index.month]):
        g = g.loc[:, g.notna().sum() >= min_obs]
        if g.shape[1] < min_stocks:
            continue
        c = g.corr(min_periods=min_obs).to_numpy()
        iu = np.triu_indices_from(c, 1)
        out[pd.Timestamp(year=y, month=m, day=1)] = np.nanmean(c[iu])
    return pd.Series(out, name="avg_pairwise_corr")


def variance_ratio(r: pd.Series, q: int) -> float:
    r = r.dropna().to_numpy()
    if len(r) < 3 * q:
        return np.nan
    v1 = r.var(ddof=1)
    cs = np.concatenate([[0], np.cumsum(r)])
    rq = cs[q:] - cs[:-q]
    return float(rq.var(ddof=1) / (q * v1))


def variance_ratio_table(R: pd.DataFrame, qs=(5, 21, 63, 252)) -> pd.DataFrame:
    ew = np.log1p(np.expm1(R).mean(axis=1))          # equal-weight daily-rebalanced market
    rows = []
    for q in qs:
        vr = R.apply(lambda s: variance_ratio(s, q))
        rows.append({"q_days": q, "VR_equal_weight_market": variance_ratio(ew, q),
                     "VR_stock_median": vr.median(), "VR_stock_share_gt1": (vr > 1).mean()})
    return pd.DataFrame(rows)
