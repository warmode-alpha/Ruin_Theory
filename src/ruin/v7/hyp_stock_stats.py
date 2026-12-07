"""Stock-level and broad-market (below top 100) risk statistics on a like-for-like Yahoo survivor sample:
India (NSE survivors), Brazil, China (random 2,000 of SSE+SZSE), Indonesia. Dec 2026, hypotheses v3.

Per market:
  single stock (median across eligible stocks, 1y forward windows from every 3rd month start):
    annualised SD, MAD, semi-deviation, downside deviation below 0, P(stock halves within 1y)
  EW portfolios (monthly rebalanced, eligible stocks): all, top 100 by trailing traded value, rest:
    SD, MAD, semidev, up/down ratio, max DD, share of days >30% below peak, longest such spell,
    VR 1m/3m/1y, P(down month | down month), 5y halving actual / 3-month block shuffle / daily shuffle
  30-stock floor (5y halving; all and top 100), delayed-beta share, zero-return share, limit-hit share
Usage: python -m ruin.v7.hyp_stock_stats [market ...]  -> outputs/tables/v7/hyp_stock_stats.csv
"""
import sys
import warnings

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT
from ..v6 import xmarket as X

warnings.filterwarnings("ignore")
OUT = PROJECT_ROOT / "outputs" / "tables" / "v7"
MK = ["in_yahoo", "brazil", "china", "indonesia"]
LIMITS = {"in_yahoo": (0.05, 0.10, 0.20), "china": (0.10, 0.20, 0.05), "indonesia": (0.07, 0.10, 0.15, 0.20, 0.25, 0.35),
          "brazil": ()}
rng = np.random.default_rng(11)


def _ew_split():
    """EW daily log returns for all eligible, the 100 most traded (trailing 1y median USD value; the top half when
    fewer than 200 are eligible) and the rest."""
    P, cal, V = X.G["P"], X.G["cal"], X.G["V"]
    starts = sorted(X.G["elig"])
    idx = [cal.get_loc(x) for x in starts]
    out = {"all": [], "top100": [], "rest": []}
    for a, b, s in zip(idx[:-1], idx[1:], starts[:-1]):
        js = X.G["elig"][s]
        seg = P[a:b + 1, js]
        ok = np.isfinite(seg).all(0)
        if ok.sum() < 30:
            continue
        js2, W = js[ok], seg[:, ok] / seg[0, ok]
        med = np.nanmedian(V[max(a - 252, 0):a, js2], axis=0)
        top = np.argsort(-np.nan_to_num(med, nan=-1))[:min(100, len(js2) // 2)]   # Brazil: often <200 eligible
        rest = np.setdiff1d(np.arange(len(js2)), top)
        for k, c in (("all", slice(None)), ("top100", top), ("rest", rest)):
            v = W[:, c].mean(1)
            out[k].append(pd.Series(np.diff(np.log(v)), index=cal[a + 1:b + 1]))
    res = {}
    for k, v in out.items():
        l = pd.concat(v)
        res[k] = l[~l.index.duplicated()]
    return res


def _block(l, L):
    n = len(l) // L
    b = l[:n * L].reshape(n, L)
    return b[rng.permutation(n)].ravel()


def _port_stats(l: pd.Series, tag: str) -> dict:
    lv = l.to_numpy()
    a = np.sqrt(252)
    mu = lv.mean()
    sd = lv.std() * a
    mad = np.abs(lv - mu).mean() * a
    semi = np.sqrt((np.minimum(lv - mu, 0) ** 2).mean()) * a
    up = np.sqrt((np.maximum(lv - mu, 0) ** 2).mean()) * a
    w = np.exp(np.cumsum(lv))
    dd = w / np.maximum.accumulate(w)
    under = dd < 0.7
    best = sp = 0
    for u in under:
        sp = sp + 1 if u else 0
        best = max(best, sp)

    def vr(k):
        y = np.add.reduceat(lv, np.arange(0, len(lv), k))[:-1]
        return y.var() / (k * lv.var())
    def svr(k, sign):
        """Downside (sign=-1) or upside (+1) variance ratio: semi-variance of k-day sums about k*mean over
        k times the daily semi-variance. >1 = moves in that direction build up over k days."""
        y = np.add.reduceat(lv, np.arange(0, len(lv), k))[:-1]
        sy = np.mean(np.maximum(sign * (y - k * mu), 0) ** 2)
        sd_ = np.mean(np.maximum(sign * (lv - mu), 0) ** 2)
        return sy / (k * sd_)
    m = l.resample("ME").sum()
    d = (m < 0).astype(int)
    pdd = ((d.shift(1) == 1) & (d == 1)).sum() / max((d.shift(1) == 1).sum(), 1)
    pud = ((d.shift(1) == 0) & (d == 0)).sum() / max((d.shift(1) == 0).sum(), 1)
    r = {"cagr": np.exp(mu * 252) - 1, "sd": sd, "mad": mad, "semidev": semi, "up_down_ratio": up / semi,
         "maxdd": 1 - dd.min(), "frac_below30": under.mean(), "longest_below30": best,
         "vr1m": vr(21), "vr3m": vr(63), "vr1y": vr(252), "dvr3m": svr(63, -1), "uvr3m": svr(63, 1),
         "dvr1y": svr(252, -1), "uvr1y": svr(252, 1), "p_down_after_down": pdd, "p_up_after_up": pud,
         "halve5_actual": X._halve5(lv), "halve5_block3m": np.mean([X._halve5(_block(lv, 63)) for _ in range(30)]),
         "halve5_daily_shuffle": np.mean([X._halve5(rng.permutation(lv)) for _ in range(30)])}
    return {f"{tag}_{k}": v for k, v in r.items()}


def _stock_stats(market) -> dict:
    P, cal = X.G["P"], X.G["cal"]
    starts = sorted(X.G["elig"])
    sd, mad, semi, d0, h1, zs, lim = [], [], [], [], [], [], []
    lims = LIMITS.get(market, ())
    for s in starts[::3]:
        i0 = cal.get_loc(s)
        if i0 + 252 >= len(cal):
            break
        js = X.G["elig"][s]
        seg = P[i0:i0 + 253, js]
        ok = np.isfinite(seg).all(0)
        seg = seg[:, ok]
        r = np.diff(np.log(seg), axis=0)
        mu = r.mean(0)
        sd.append(np.median(r.std(0)))
        mad.append(np.median(np.abs(r - mu).mean(0)))
        semi.append(np.median(np.sqrt((np.minimum(r - mu, 0) ** 2).mean(0))))
        d0.append(np.median(np.sqrt((np.minimum(r, 0) ** 2).mean(0))))
        h1.append(((seg / seg[0]).min(0) <= 0.5).mean())
        zs.append((r == 0).mean())
        if lims:
            ab = np.abs(np.expm1(r))
            hit = np.zeros_like(ab, bool)
            for L in lims:
                hit |= (ab > L - 0.0025) & (ab <= L + 0.0006)
            lim.append(hit.mean())
    a = np.sqrt(252)
    return {"stock_sd": np.mean(sd) * a, "stock_mad": np.mean(mad) * a, "stock_semidev": np.mean(semi) * a,
            "stock_downdev0": np.mean(d0) * a, "stock_p_halve_1y": np.mean(h1), "zero_ret_share": np.mean(zs),
            "limit_hit_share": np.mean(lim) if lim else np.nan}


def _lag_share(l):
    cal, I = X.G["cal"], X.G["I"]
    ir = pd.Series(np.diff(np.log(I)), index=cal[1:]).reindex(l.index).fillna(0).to_numpy()
    lv = l.to_numpy()
    Xm = np.column_stack([np.ones(len(ir) - 5)] + [ir[5 - k:len(ir) - k] for k in range(6)])
    b = np.linalg.lstsq(Xm, lv[5:], rcond=None)[0]
    return b[2:].sum() / b[1:].sum()


def run(market):
    if not (X.PROC / f"{market}.npz").exists():
        X.build(market)
    X.load(market)
    ser = _ew_split()
    row = {"market": market, "stocks_per_start": float(np.median([len(v) for v in X.G["elig"].values()])),
           "first_start": str(min(X.G["elig"]).date())}
    row.update(_stock_stats(market))
    for k in ("all", "top100", "rest"):
        row.update(_port_stats(ser[k], k))
    row["lag_share_beta_rest"] = _lag_share(ser["rest"])
    row.update(X._floor_variants())
    return row


def main(markets):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "hyp_stock_stats.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    new = pd.DataFrame([run(m) for m in markets])
    d = pd.concat([old[~old["market"].isin(markets)] if len(old) else old, new], ignore_index=True)
    d.to_csv(f, index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.3f}".format):
        print(d.set_index("market").T)


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a in MK] or MK)
