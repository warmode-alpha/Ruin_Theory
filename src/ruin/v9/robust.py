"""v9 robustness for the cross-market paper: confidence intervals, survivorship adjustment, ruin in US dollars.

Steps (after `python -m ruin.v9.pipeline`, which rebuilds every v6/v7 table on fresh data into outputs/tables/v9):
  usd     per start, the same eligible stocks and the same random draws as the main run (same seed), wealth
          converted to US dollars at the day's exchange rate: P(halve 5y) for n = 1, 10, 30, index, EW all.
  ci      circular moving-block bootstrap over start months (block = 60 months = the horizon, B = 2,000):
          95% intervals for each market's mean per-start ruin probability, and for India (all firms; survivors)
          minus each foreign market on common start months (paired, so shared crises stay in both).
  surv    survivorship adjustment.  India gives the bias of a survivor-only sample: g_n = p_full / p_surv.
          A foreign survivor estimate p_f is adjusted to p_f * (1 + k (g_n - 1)): k = 1 means the foreign
          market loses as many firms (in ruin terms) as India, k = 2 twice as many.  We report k = 1, 2, 3 and
          the break-even k* at which the adjusted foreign floor equals India's survivorship-free floor.
  vr      overlapping variance ratios of each EW market with Lo-MacKinlay heteroskedasticity-robust z statistics.
  Output: CSVs in outputs/tables/v9/ (robust_ci, robust_diff, robust_surv, robust_usd, robust_vr).

Usage: PYTHONPATH=src python -m ruin.v9.robust [usd] [ci] [surv]
"""
from __future__ import annotations

import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT
from ..v6 import xmarket as X

TDIR = PROJECT_ROOT / "outputs" / "tables" / "v9"
MARKETS = ["india", "india_survivors", "brazil", "korea", "taiwan", "indonesia", "south_africa", "us"]
FOREIGN = MARKETS[2:]
SIZES = (1, 10, 30)
BLOCK, B = 60, 2000
FXM = {"india": "india", "india_survivors": "india"}


# ---------------------------------------------------------------------------
# usd
# ---------------------------------------------------------------------------
def _usd_start(s):
    P, I, cal, fx = X.G["P"], X.G["I"], X.G["cal"], X.G["fx"]
    i0 = cal.get_loc(s)
    js_all = X.G["elig"].get(s, np.array([], int))
    H = 252 * 5
    if i0 + H > len(cal) - 1 or len(js_all) < 40:
        return None
    seg = P[i0:i0 + H + 1, js_all]
    ok = np.isfinite(seg).all(0)
    js = js_all[ok]
    if len(js) < 40:
        return None
    conv = fx[i0] / fx[i0:i0 + H + 1]                      # local units per USD: USD value = local / fx
    W = seg[:, ok] / seg[0, ok] * conv[:, None]
    WI = I[i0:i0 + H + 1] / I[i0] * conv
    rng = np.random.default_rng([20261208, i0])
    m = min(30, len(js))
    picks = np.stack([rng.permutation(len(js))[:m] for _ in range(X.N_DRAWS)])
    cs = np.cumsum(W[:, picks], axis=2)
    r = {"start": s, "usd_n1": float((W.min(0) <= 0.5).mean()), "usd_index": float(WI.min() <= 0.5),
         "usd_ew_all": float(W.mean(1).min() <= 0.5), "fx_change_5y": float(conv[-1] - 1)}
    for n in (10, 30):
        if n <= m:
            r[f"usd_n{n}"] = float(((cs[:, :, n - 1] / n).min(0) <= 0.5).mean())
    return r


def step_usd():
    out = []
    for mkt in MARKETS:
        X.load(mkt)
        X.G["fx"] = X._fx(FXM.get(mkt, mkt), X.G["cal"]).to_numpy(float)
        X.G["fx"] = pd.Series(X.G["fx"]).ffill().bfill().to_numpy()
        with mp.get_context("fork").Pool(4) as pool:
            res = [r for r in pool.map(_usd_start, sorted(X.G["elig"]), chunksize=2) if r]
        d = pd.DataFrame(res).assign(market=mkt)
        d.to_parquet(X.PROC / f"{mkt}_usd_per_start.parquet", index=False)
        out.append(d)
        print(mkt, len(d), d.drop(columns=["start", "market"]).mean().round(3).to_dict(), flush=True)


# ---------------------------------------------------------------------------
# ci
# ---------------------------------------------------------------------------
def _cbb_index(n, rng):
    """Circular block bootstrap indices of length n with block BLOCK."""
    k = int(np.ceil(n / BLOCK))
    st = rng.integers(0, n, k)
    return ((st[:, None] + np.arange(BLOCK)[None, :]) % n).ravel()[:n]


def _per_start(mkt):
    a = pd.read_parquet(X.PROC / f"{mkt}_per_start.parquet")
    a = a[a["T"] == 5].copy()
    a["m"] = pd.to_datetime(a["start"]).dt.to_period("M")
    cols = {f"p50_n{n}": f"n{n}" for n in SIZES} | {"idx_p50": "index", "ew_all_p50": "ew_all"}
    a = a.rename(columns=cols).set_index("m")[list(cols.values())]
    u = X.PROC / f"{mkt}_usd_per_start.parquet"
    if u.exists():
        d = pd.read_parquet(u)
        d["m"] = pd.to_datetime(d["start"]).dt.to_period("M")
        a = a.join(d.set_index("m")[["usd_n1", "usd_n10", "usd_n30", "usd_index", "usd_ew_all"]])
    return a


def step_ci():
    rng = np.random.default_rng(20261208)
    data = {m: _per_start(m) for m in MARKETS}
    rows = []
    for m, a in data.items():
        n = len(a)
        idx = [_cbb_index(n, rng) for _ in range(B)]
        for c in a.columns:
            v = a[c].to_numpy(float)
            bs = np.array([np.nanmean(v[i]) for i in idx])
            rows.append({"market": m, "stat": c, "est": np.nanmean(v), "lo": np.nanpercentile(bs, 2.5),
                         "hi": np.nanpercentile(bs, 97.5), "se": np.nanstd(bs), "starts": n})
    ci = pd.DataFrame(rows)
    ci.to_csv(TDIR / "robust_ci.csv", index=False)
    drows = []
    for base in ("india", "india_survivors"):
        for f in FOREIGN:
            j = data[base].join(data[f], lsuffix="_a", rsuffix="_b", how="inner")
            n = len(j)
            idx = [_cbb_index(n, rng) for _ in range(B)]
            for c in ("n1", "n10", "n30", "index", "ew_all", "usd_n30"):
                if f"{c}_a" not in j:
                    continue
                dv = (j[f"{c}_a"] - j[f"{c}_b"]).to_numpy(float)
                bs = np.array([np.nanmean(dv[i]) for i in idx])
                drows.append({"base": base, "foreign": f, "stat": c, "diff": np.nanmean(dv),
                              "lo": np.nanpercentile(bs, 2.5), "hi": np.nanpercentile(bs, 97.5),
                              "p_le0": float((bs <= 0).mean()), "common_starts": n})
    pd.DataFrame(drows).to_csv(TDIR / "robust_diff.csv", index=False)
    print(ci.pivot(index="market", columns="stat", values="est").round(3))


# ---------------------------------------------------------------------------
# survivorship
# ---------------------------------------------------------------------------
def step_surv():
    s = pd.read_csv(TDIR / "xmarket_summary.csv").set_index("market")
    rows = []
    for n in SIZES:
        col = f"p50_5y_n{n}"
        full, surv = s.loc["india", col], s.loc["india_survivors", col]
        g = full / surv
        for f in FOREIGN:
            p = s.loc[f, col]
            r = {"n": n, "market": f, "p_surv": p, "india_full": full, "india_surv": surv, "g": g}
            for k in (1, 2, 3):
                r[f"adj_k{k}"] = min(1.0, p * (1 + k * (g - 1)))
            r["k_breakeven"] = (full / p - 1) / (g - 1) if g > 1 else np.inf
            rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(TDIR / "robust_surv.csv", index=False)
    print(d.round(3).to_string())


def lo_mackinlay(r, q):
    """Overlapping variance ratio and heteroskedasticity-robust z statistic (Lo and MacKinlay 1988)."""
    r = np.asarray(r, float)
    n, mu = len(r), r.mean()
    e = r - mu
    s1 = (e ** 2).sum() / (n - 1)
    cq = np.convolve(r, np.ones(q), "valid")
    m = q * (n - q + 1) * (1 - q / n)
    sq = ((cq - q * mu) ** 2).sum() / m
    vr = sq / s1
    den = (e ** 2).sum() ** 2
    theta = sum((2 * (q - j) / q) ** 2 * n * ((e[j:] ** 2) * (e[:-j] ** 2)).sum() / den for j in range(1, q))
    return vr, (vr - 1) / np.sqrt(theta / n)


def step_vr():
    rows = []
    for mkt in ["india", "brazil", "korea", "taiwan", "indonesia", "south_africa", "us", "in_yahoo", "china"]:
        X.load(mkt)
        l, _ = X._ew_series()
        r = {"market": mkt}
        for q, nm in ((21, "1m"), (63, "3m"), (252, "1y")):
            r[f"vr_{nm}"], r[f"z_{nm}"] = lo_mackinlay(l.to_numpy(), q)
        rows.append(r)
        print(r, flush=True)
    pd.DataFrame(rows).to_csv(TDIR / "robust_vr.csv", index=False)


def step_univ():
    """Sizes of the full Yahoo listings from which the US and China random 2,000 were drawn."""
    rows = [{"market": m, "listed": len(pd.read_csv(X.RAW / f"{m}_universe_full.csv"))} for m in ("us", "china")]
    pd.DataFrame(rows).to_csv(TDIR / "universe_sizes.csv", index=False)


def step_usd_table():
    rows = []
    for m in MARKETS:
        d = pd.read_parquet(X.PROC / f"{m}_usd_per_start.parquet")
        rows.append({"market": m, **d.drop(columns=["start", "market"]).mean().to_dict(),
                     "fx_change_5y_median": d["fx_change_5y"].median()})
    pd.DataFrame(rows).to_csv(TDIR / "robust_usd.csv", index=False)


if __name__ == "__main__":
    TDIR.mkdir(parents=True, exist_ok=True)
    steps = [a for a in sys.argv[1:] if a in ("usd", "ci", "surv", "vr", "univ")] or ["usd", "ci", "surv", "vr", "univ"]
    for st in steps:
        {"usd": lambda: (step_usd(), step_usd_table()), "ci": step_ci, "surv": step_surv, "vr": step_vr, "univ": step_univ}[st]()
