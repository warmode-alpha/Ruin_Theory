"""Do the India ruin findings hold in other markets?  One engine, applied identically to every market.

Markets: India (CMIE Prowess, survivorship-free, and the same data restricted to firms still listed at the end:
"survivors only"), Brazil, Korea, Taiwan, Indonesia, South Africa, US (Yahoo Finance: firms listed today only,
so survivorship-biased by construction).  The India survivors-only run measures what that bias does to each
statistic, so each foreign number can be read against the India gap.

Common design (deliberately simpler than the India main engine, so it can run on Yahoo data):
  * starts: first trading day of each month, Aug 2005 to the last month with 5 years of data after it;
  * eligibility at a start: price on >= 126 of the previous 252 trading days, no-trade (zero volume) on <= 5% of
    them, median daily traded value >= USD 100k in 2026 dollars (deflated at 2.5%/yr; local currency converted
    at the day's FX rate) — the analogue of India's Rs 1 crore rule;
  * wealth: adjusted close (splits + dividends) forward-filled; India exits keep their delisting value
    (Prowess engine); Yahoo has no exits;
  * equal-weight buy-and-hold, 300 nested random portfolios n = 1..30 per start; ruin = wealth touches 50%
    of start within 5 years (also 1 year);
  * index: the market's broad index (total return for India, Brazil, US; price index elsewhere — this makes
    the index look riskier, so the stock/index gap is understated there).

Statistics (same definitions as `ruin.v5.ruin_structure` and `ruin.v5.stop_rules`):
  (a) floor     P(halve) at n = 1, 10, 30 vs the index; average pairwise correlation of daily returns in calm
                quarters vs crash quarters (index >= 20% below its trailing 1-year high);
  (b) source    share of single-stock halvings hit while the index is >= 20% below its running peak since the
                start; share of ten-stock halving dates in the worst 10% of calendar quarters (by hit count);
  (c) stop      ten-stock portfolios (100 per start): 20% trailing stop, proceeds to the index, buy the stock
                back when it closes at or above its pre-stop peak; signals at a close, fills at the next close,
                0.2% cost per trade; P(halve) and expected geometric CAGR vs buy-and-hold;
  (d) regime    P(halve 5y) for starts before 2015 vs 2015 on, with Newey-West SEs, and before ex 2007-01..2009-03
                vs after ex 2019-01..2020-03.

Usage: python -m ruin.v6.xmarket [build|run|tables] [market ...]
"""
from __future__ import annotations

import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..v5.ruin_structure import _nw_diff
from .xmarket_data import MARKETS, RAW

PROC = PROJECT_ROOT / "data" / "processed" / "xmarket"
TDIR = PROJECT_ROOT / "outputs" / "tables" / "v6"
FIRST = pd.Timestamp("2005-08-01")
BREAK = pd.Timestamp("2015-01-01")
HOR = (1, 5)
SIZES = (1, 3, 5, 10, 20, 30)
N_DRAWS = 300
N_STOP = 100
COST = 0.002
FX = {"india": "INR=X", "brazil": "BRL=X", "korea": "KRW=X", "taiwan": "TWD=X", "indonesia": "IDR=X",
      "south_africa": "ZAR=X", "china": "CNY=X", "in_yahoo": "INR=X", "us": None}
ALL = ["india", "india_survivors"] + list(MARKETS)
G: dict = {}


# ---------------------------------------------------------------------------
# build: one panel per market (prices P, traded value V, index I) on the market's own calendar
# ---------------------------------------------------------------------------
def _despike(P: pd.DataFrame, thr=0.4) -> pd.DataFrame:
    """Remove one-day spikes that reverse the next day (|log move| > thr both ways, opposite signs)."""
    lr = np.log(P.ffill()).diff()
    a, b = lr.to_numpy(), lr.shift(-1).to_numpy()
    spike = (np.abs(a) > thr) & (np.abs(b) > thr) & (np.sign(a) == -np.sign(b))
    return P.mask(pd.DataFrame(spike, index=P.index, columns=P.columns))


def _fx(market, cal):
    import yfinance as yf
    if FX[market] is None:
        return pd.Series(1.0, index=cal)
    f = PROC / f"fx_{market}.parquet"
    if not f.exists():
        d = yf.download(FX[market], start="2000-01-01", auto_adjust=True, progress=False)["Close"].squeeze()
        d.rename("fx").to_frame().to_parquet(f)
    s = pd.read_parquet(f)["fx"]
    s = s[s > 0]
    return s.reindex(cal.union(s.index)).ffill().bfill().reindex(cal)


def build(market):
    PROC.mkdir(parents=True, exist_ok=True)
    if market.startswith("india"):
        proc = load_config().data.processed_dir
        P = pd.read_parquet(proc / "adj_close_wide.parquet")              # exits extended with delisting value
        obs = pd.read_parquet(proc / "adj_close_wide_observed.parquet")
        pc = pd.read_parquet(proc / "prices_clean.parquet", columns=["date", "ticker", "traded_value", "volume"])
        V = pc.pivot(index="date", columns="ticker", values="traded_value").reindex(index=P.index, columns=P.columns)
        I = pd.read_parquet(proc / "benchmark_clean.parquet")["adj_close"].reindex(P.index).ffill()
        obs = obs.reindex_like(P)
        traded = obs.notna() & (V.fillna(0) > 0)
        if market == "india_survivors":
            ex = pd.read_csv(PROJECT_ROOT / "data" / "reference" / "prowess_exits.csv")
            alive = set(ex.loc[~ex["exited"], "ticker"])
            keep = [c for c in P.columns if c in alive]
            P, V, traded = obs[keep], V[keep], traded[keep]                # no exits at all, as on Yahoo
        P = P.ffill()                                                      # no-trade days: last price
        fxm = "india"
    else:
        P = pd.read_parquet(RAW / f"{market}_close.parquet")
        vol = pd.read_parquet(RAW / f"{market}_volume.parquet").reindex_like(P)
        I = pd.read_parquet(RAW / f"{market}_index.parquet")["index"]
        cnt = P.notna().sum(1)
        cal = P.index[cnt >= np.maximum(20, 0.5 * cnt.rolling(21, center=True, min_periods=1).median())]  # drop holidays
        cal = cal.intersection(I.dropna().index)
        P, vol, I = P.reindex(cal), vol.reindex(cal), I.reindex(cal)
        P = P.where(P > 0)
        if market == "brazil":                                 # one share class per firm (most traded)
            tv = (P * vol).median()
            root = pd.Series(P.columns.str[:4], index=P.columns)
            tv = tv.dropna()
            keep = tv.groupby(root[tv.index]).idxmax().tolist()
            P, vol = P[keep], vol[keep]
        P = _despike(P)
        # Yahoo writes the previous close with zero volume on no-trade days: treat as no trade
        traded = P.notna() & (vol.fillna(0) > 0)
        V = P * vol
        # inside a stock's life, forward-fill; after its last price, NaN (no exits on Yahoo)
        last = P.apply(pd.Series.last_valid_index)
        P = P.ffill()
        for c, d in last.items():
            if d is not None:
                P.loc[P.index > d, c] = np.nan
        fxm = market
    cal = P.index
    fx = _fx(fxm, cal).to_numpy()
    yrs = (pd.Timestamp("2026-06-30") - cal).days.to_numpy() / 365.25
    thr = 100_000 / 1.025 ** yrs                                            # USD, deflated to the day
    Vusd = V.to_numpy(float) / fx[:, None]
    starts = pd.DatetimeIndex(sorted(pd.Series(cal, index=cal).groupby(cal.to_period("M")).first().values))
    starts = starts[(starts >= FIRST)]
    Pv = P.to_numpy(float)
    TR = traded.to_numpy(bool)
    elig = {}
    for s in starts:
        i0 = cal.get_loc(s)
        if i0 < 252:
            continue
        w = slice(i0 - 252, i0)
        listed = np.isfinite(Pv[w]).sum(0)
        tr = TR[w].sum(0)
        medv = np.nanmedian(np.where(TR[w], Vusd[w], np.nan), axis=0)
        ok = (listed >= 126) & (tr >= 0.95 * listed) & (medv >= thr[i0]) & np.isfinite(Pv[i0]) & TR[i0]
        elig[s] = np.where(ok)[0]
    np.savez_compressed(PROC / f"{market}.npz", P=Pv.astype(np.float64), I=I.to_numpy(float),
                        V=np.where(TR, Vusd, np.nan).astype(np.float32),
                        cal=cal.values.astype("datetime64[ns]"), cols=np.array(P.columns, dtype=str))
    pd.DataFrame([(s, j) for s, js in elig.items() for j in js], columns=["start", "j"]).to_parquet(
        PROC / f"{market}_elig.parquet")
    n = pd.Series({s: len(js) for s, js in elig.items()})
    print(market, P.shape, "eligible per start: median", int(n.median()), "min", int(n.min()), "max", int(n.max()))


def load(market):
    z = np.load(PROC / f"{market}.npz")
    G["P"] = z["P"]
    G["I"] = pd.Series(z["I"]).ffill().to_numpy()
    G["cal"] = pd.DatetimeIndex(z["cal"])
    G["V"] = z["V"] if "V" in z.files else None
    e = pd.read_parquet(PROC / f"{market}_elig.parquet")
    G["elig"] = {s: g["j"].to_numpy() for s, g in e.groupby("start")}
    q = pd.Series(G["I"], index=G["cal"]).resample("QE").last()
    G["qret"] = q.pct_change().dropna()


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def _first_hit(W, level=0.5):
    hit = W <= level
    any_ = hit.any(axis=0)
    return any_, np.where(any_, hit.argmax(axis=0), -1)


def _stop_paths(W, WI, picks):
    """20% trailing stop -> index, buy back at the pre-stop peak. W: (H+1, m) stock wealth from 1;
    picks: (K, 10) column indices. Returns portfolio value paths (H+1, K) with and without the rule."""
    H = W.shape[0] - 1
    K, n = picks.shape
    cur = picks.ravel()
    inpos = np.ones(cur.size, bool)
    units = np.full(cur.size, 1.0 / n)                      # stock units (W starts at 1) or index units
    peak = np.ones(cur.size)
    exit_peak = np.full(cur.size, np.inf)
    sell = np.zeros(cur.size, bool)
    buy = np.zeros(cur.size, bool)
    vals = np.empty((H + 1, cur.size))
    vals[0] = units
    trades = np.zeros(cur.size)
    for t in range(1, H + 1):
        px, ix = W[t, cur], WI[t]
        if sell.any():                                       # fill at today's close
            v = units[sell] * px[sell] * (1 - COST)
            units[sell] = v / ix
            exit_peak[sell] = peak[sell]
            inpos[sell] = False
            trades[sell] += 1
            sell[:] = False
        if buy.any():
            v = units[buy] * ix * (1 - COST)
            units[buy] = v / px[buy]
            peak[buy] = px[buy]
            inpos[buy] = True
            trades[buy] += 1
            buy[:] = False
        vals[t] = np.where(inpos, units * px, units * ix)
        peak = np.where(inpos, np.maximum(peak, px), peak)
        sell = inpos & (px <= 0.8 * peak) & np.isfinite(px)
        buy = ~inpos & (px >= exit_peak)
    port = vals.reshape(H + 1, K, n).sum(2)
    return port, trades.reshape(K, n).sum(1)


def run_start(s):
    P, I, cal = G["P"], G["I"], G["cal"]
    i0 = cal.get_loc(s)
    js_all = G["elig"].get(s, np.array([], int))
    rng = np.random.default_rng([20261204, i0])
    rows, hits = [], []
    for T in HOR:
        H = 252 * T
        if i0 + H > len(cal) - 1 or len(js_all) < 40:
            continue
        seg = P[i0:i0 + H + 1, js_all]
        ok = np.isfinite(seg).all(0)                         # alive for the full horizon (Prowess: incl. exits)
        js = js_all[ok]
        if len(js) < 40:
            continue
        W = seg[:, ok] / seg[0, ok]
        WI = I[i0:i0 + H + 1] / I[i0]
        idd = WI / np.maximum.accumulate(WI)
        h1, k1 = _first_hit(W)
        r = {"start": s, "T": T, "n_elig": len(js_all), "n_used": len(js),
             "share_dropped": 1 - len(js) / len(js_all), "idx_p50": float(WI.min() <= 0.5),
             "idx_cagr": WI[-1] ** (1 / T) - 1, "idx_maxdd": 1 - idd.min(), "ew_all_p50": float(W.mean(1).min() <= 0.5)}
        m = min(30, len(js))
        picks = np.stack([rng.permutation(len(js))[:m] for _ in range(N_DRAWS)])
        cs = np.cumsum(W[:, picks], axis=2)
        for n in SIZES:
            if n <= m:
                r[f"p50_n{n}"] = float(((cs[:, :, n - 1] / n).min(0) <= 0.5).mean())
        r["p50_n1"] = h1.mean()                              # every eligible stock, not only the draws
        for k in k1[h1]:
            hits.append({"start": s, "T": T, "n": 1, "hit": cal[i0 + k], "idx_dd": 1 - idd[k]})
        W10 = cs[:, :, 9] / 10
        h10, k10 = _first_hit(W10)
        for k in k10[h10]:
            hits.append({"start": s, "T": T, "n": 10, "hit": cal[i0 + k], "idx_dd": 1 - idd[k]})
        if T == 5:
            pk = np.stack([rng.permutation(len(js))[:10] for _ in range(N_STOP)])
            base = W[:, pk].mean(2)
            stp, tr = _stop_paths(W, WI, pk)
            for name, V in (("bh", base), ("stop", stp)):
                r[f"{name}10_p50"] = float((V.min(0) <= 0.5).mean())
                r[f"{name}10_geo"] = float(np.exp(np.log(np.maximum(V[-1], 1e-9)).mean() / T) - 1)
                r[f"{name}10_mean"] = float(V[-1].mean() ** (1 / T) - 1)
            r["stop10_trades_py"] = tr.mean() / T
        rows.append(r)
    return rows, hits


def _corr_quarters():
    P, I, cal = G["P"], G["I"], G["cal"]
    starts = pd.DatetimeIndex(sorted(G["elig"]))
    out = []
    for i in range(300, len(cal) - 63, 63):
        m = starts.searchsorted(cal[i], "right") - 1
        if m < 0:
            continue
        js = G["elig"][starts[m]]
        r = np.diff(np.log(P[i:i + 64, js]), axis=0)
        good = np.isfinite(r).all(0) & (np.nanstd(r, 0) > 0)
        r = r[:, good]
        if r.shape[1] < 30:
            continue
        z = (r - r.mean(0)) / r.std(0)
        N = z.shape[1]
        rho = (N * z.mean(1).var() - 1) / (N - 1)
        dd = 1 - I[i + 63] / np.nanmax(I[max(0, i - 252):i + 64])
        out.append({"date": cal[i], "avg_corr": rho, "idx_dd": dd})
    return pd.DataFrame(out)


def step_run(markets):
    TDIR.mkdir(parents=True, exist_ok=True)
    for mkt in markets:
        load(mkt)
        starts = sorted(G["elig"])
        with mp.get_context("fork").Pool(4) as pool:
            res = pool.map(run_start, starts, chunksize=2)
        agg = pd.DataFrame([a for r in res for a in r[0]])
        hits = pd.DataFrame([h for r in res for h in r[1]])
        agg.to_parquet(PROC / f"{mkt}_per_start.parquet", index=False)
        hits.to_parquet(PROC / f"{mkt}_hits.parquet", index=False)
        _corr_quarters().to_parquet(PROC / f"{mkt}_corr.parquet", index=False)
        print(mkt, agg.shape, hits.shape, flush=True)


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
def summarise(mkt):
    agg = pd.read_parquet(PROC / f"{mkt}_per_start.parquet")
    hits = pd.read_parquet(PROC / f"{mkt}_hits.parquet")
    corr = pd.read_parquet(PROC / f"{mkt}_corr.parquet")
    a = agg[agg["T"] == 5].sort_values("start")
    a1 = agg[agg["T"] == 1]
    r = {"market": mkt, "starts": len(a), "first_start": a["start"].min().date(), "last_start": a["start"].max().date(),
         "stocks_per_start": a["n_elig"].median(), "share_dropped_5y": a["share_dropped"].mean()}
    for n in SIZES:
        r[f"p50_5y_n{n}"] = a.get(f"p50_n{n}", pd.Series(np.nan)).mean()
    r["p50_5y_index"] = a["idx_p50"].mean()
    r["p50_5y_ew_all"] = a["ew_all_p50"].mean()
    r["p50_1y_n1"], r["p50_1y_n10"], r["p50_1y_index"] = a1["p50_n1"].mean(), a1["p50_n10"].mean(), a1["idx_p50"].mean()
    r["idx_cagr_5y"] = a["idx_cagr"].mean()
    crash = corr["idx_dd"] >= 0.20
    r["corr_calm"], r["corr_crash"], r["crash_quarters"] = corr.loc[~crash, "avg_corr"].mean(), \
        corr.loc[crash, "avg_corr"].mean(), int(crash.sum())
    # (b)
    h1 = hits[(hits["T"] == 5) & (hits["n"] == 1)]
    h10 = hits[(hits["T"] == 5) & (hits["n"] == 10)]
    r["share_n1_hits_idx_down20"] = (h1["idx_dd"] >= 0.2).mean()
    r["share_n10_hits_idx_down20"] = (h10["idx_dd"] >= 0.2).mean()
    nq = pd.period_range(a["start"].min(), a["start"].max() + pd.DateOffset(years=5), freq="Q").size
    for nm, h in (("n1", h1), ("n10", h10)):
        hm = h.drop_duplicates(["start", "hit"]) if nm == "n10" else h
        byq = hm.groupby(hm["hit"].dt.to_period("Q")).size().sort_values(ascending=False)
        r[f"share_{nm}_hits_top10pct_quarters"] = byq.iloc[: int(round(0.1 * nq))].sum() / byq.sum() if len(byq) else np.nan
        if nm == "n10":
            r["top_quarters_n10"] = ", ".join(f"{q} ({v / byq.sum():.0%})" for q, v in byq.iloc[:3].items())
    # (c)
    for k in ("bh10_p50", "stop10_p50", "bh10_geo", "stop10_geo", "bh10_mean", "stop10_mean", "stop10_trades_py"):
        r[k] = a[k].mean()
    d = a["stop10_geo"] - a["bh10_geo"]
    from ..empirical import newey_west_se
    r["stop_minus_bh_geo"], r["stop_minus_bh_geo_se"] = d.mean(), newey_west_se(d.to_numpy(), 60)
    # (d)
    post = (a["start"] >= BREAK).to_numpy()
    for nm, col in (("n1", "p50_n1"), ("n10", "p50_n10")):
        dd, se = _nw_diff(a[col], post, 60)
        r[f"pre_{nm}"], r[f"post_{nm}"], r[f"diff_{nm}"], r[f"diff_{nm}_se"] = a.loc[~post, col].mean(), \
            a.loc[post, col].mean(), dd, se
        r[f"pre_ex_gfc_{nm}"] = a.loc[~post & ~a["start"].between("2007-01-01", "2009-03-31"), col].mean()
        r[f"post_ex_covid_{nm}"] = a.loc[post & ~a["start"].between("2019-01-01", "2020-03-31"), col].mean()
    r["post_starts"] = int(post.sum())
    return r


def step_tables(markets):
    TDIR.mkdir(parents=True, exist_ok=True)
    s = pd.DataFrame([summarise(m) for m in markets if (PROC / f"{m}_per_start.parquet").exists()])
    s.to_csv(TDIR / "xmarket_summary.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 80, "display.float_format", "{:.3f}".format):
        print(s.set_index("market").T)
    return s


# ---------------------------------------------------------------------------
# floor: why is India's floor higher?  Shapley decomposition of the 5-year halving rate of the
# broad equal-weight portfolio into drift, average stock volatility, average correlation and shape
# ---------------------------------------------------------------------------
FLOOR_FACTORS = ("drift", "stock_vol", "corr", "shape")


def _ew_series():
    """Daily log return of the equal-weight portfolio of eligible stocks, bought at each month start and held
    to the next (buy-and-hold within the month), plus the average single-stock daily volatility."""
    P, cal = G["P"], G["cal"]
    starts = sorted(G["elig"])
    idx = [cal.get_loc(x) for x in starts]
    lr, svol = [], []
    for a, b, s in zip(idx[:-1], idx[1:], starts[:-1]):
        js = G["elig"][s]
        seg = P[a:b + 1, js]
        ok = np.isfinite(seg).all(0)
        if ok.sum() < 30:
            continue
        W = seg[:, ok] / seg[0, ok]
        v = W.mean(1)
        lr.append(pd.Series(np.diff(np.log(v)), index=cal[a + 1:b + 1]))
        d = np.diff(np.log(seg[:, ok]), axis=0)
        svol.append(np.std(d, axis=0).mean() * np.sqrt(len(d)))      # sum of daily variance over the month
    l = pd.concat(lr)
    l = l[~l.index.duplicated()]
    return l, np.sqrt(np.mean(np.square(svol)) / 21)               # average stock daily vol


def _halve5(l, step=21):
    c = np.concatenate([[0.0], np.cumsum(l)])
    H = 252 * 5
    out = []
    for i in range(0, len(c) - H, step):
        out.append((c[i:i + H + 1] - c[i]).min() <= np.log(0.5))
    return float(np.mean(out))


def floor_inputs(mkt):
    load(mkt)
    l, sv = _ew_series()
    mu, sp = l.mean(), l.std()
    rho = min(1.0, (sp / sv) ** 2)
    z = ((l - mu) / sp).to_numpy()
    y = np.add.reduceat(l.to_numpy(), np.arange(0, len(l), 252))[:-1]
    vr = y.var() / (252 * l.var())
    return {"market": mkt, "mu": mu, "sp": sp, "sv": sv, "rho": rho, "z": z, "vr1y": vr, "p_actual": _halve5(l.to_numpy())}


def _synth(f, base, other, use_base):
    g = lambda k: base[k] if k in use_base else other[k]            # noqa: E731
    sig = g("sv") * np.sqrt(g("rho"))
    return g("mu") + sig * g("z")


def step_floor(markets):
    from itertools import combinations
    from math import factorial
    keys = {"drift": "mu", "stock_vol": "sv", "corr": "rho", "shape": "z"}
    inp = {m: floor_inputs(m) for m in markets}
    ind = inp["india"]
    rows = []
    for m, o in inp.items():
        # v(S): factors in S take India's value, the rest the market's own; total gap = v(all) - v(none)
        def v(S):
            use = {keys[k] for k in S}
            return _halve5(_synth(None, ind, o, use))
        n = len(FLOOR_FACTORS)
        cache = {}
        for r in range(n + 1):
            for S in combinations(FLOOR_FACTORS, r):
                cache[frozenset(S)] = v(S)
        phi = {}
        for k in FLOOR_FACTORS:
            rest = [x for x in FLOOR_FACTORS if x != k]
            tot = 0.0
            for r in range(n):
                for S in combinations(rest, r):
                    w = factorial(r) * factorial(n - r - 1) / factorial(n)
                    tot += w * (cache[frozenset(S) | {k}] - cache[frozenset(S)])
            phi[k] = tot
        rng = np.random.default_rng(20261204)
        lo = o["mu"] + o["sp"] * o["z"]
        p_iid = float(np.mean([_halve5(rng.permutation(lo)) for _ in range(20)]))
        rows.append({"market": m, "p_actual": o["p_actual"], "p_iid": p_iid, "p_model_own": cache[frozenset()],
                     "p_model_india": cache[frozenset(FLOOR_FACTORS)],
                     "drift_ann": o["mu"] * 252, "port_vol_ann": o["sp"] * np.sqrt(252),
                     "stock_vol_ann": o["sv"] * np.sqrt(252), "implied_corr": o["rho"], "vr1y": o["vr1y"],
                     **{f"phi_{k}": phi[k] for k in FLOOR_FACTORS}})
    out = pd.DataFrame(rows)
    # composition and period checks on the 30-stock floor
    comp = []
    for m in markets:
        load(m)
        comp.append({"market": m, **_floor_variants()})
    out = out.merge(pd.DataFrame(comp), on="market")
    out.to_csv(TDIR / "xmarket_floor.csv", index=False)
    step_floor_latex()
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.3f}".format):
        print(out.set_index("market").T)


def _floor_variants(n=30, draws=200):
    """30-stock 5-year halving: all eligible; the 100 most traded eligible stocks; the lower half by trailing
    volatility; start months outside 2007-01..2009-03."""
    P, cal = G["P"], G["cal"]
    res = {"all": [], "top100": [], "lowvol": [], "exgfc": []}
    rng = np.random.default_rng(7)
    for s, js in G["elig"].items():
        i0 = cal.get_loc(s)
        if i0 + 1260 > len(cal) - 1 or len(js) < 60:
            continue
        seg = P[i0:i0 + 1261, js]
        ok = np.isfinite(seg).all(0)
        js2, W = js[ok], seg[:, ok] / seg[0, ok]
        pre = P[i0 - 252:i0 + 1, js2]
        lr = np.diff(np.log(pre), axis=0)
        vol = np.nanstd(lr, axis=0)
        V = G.get("V")
        liq = V[i0 - 252:i0, js2] if V is not None else None
        def p(cols):
            if len(cols) < n:
                return np.nan
            pk = np.stack([rng.choice(cols, n, replace=False) for _ in range(draws)])
            return float((W[:, pk].mean(2).min(0) <= 0.5).mean())
        allc = np.arange(len(js2))
        res["all"].append(p(allc))
        if liq is not None:
            med = np.nanmedian(liq, axis=0)
            res["top100"].append(p(np.argsort(-np.nan_to_num(med, nan=-1))[:100]))
        res["lowvol"].append(p(np.where(vol <= np.nanmedian(vol))[0]))
        if not (pd.Timestamp("2007-01-01") <= s <= pd.Timestamp("2009-03-31")):
            res["exgfc"].append(res["all"][-1])
    return {f"floor30_{k}": float(np.nanmean(v)) if v else np.nan for k, v in res.items()}


def step_floor_latex():
    from ..v5.latex import fit
    f = pd.read_csv(TDIR / "xmarket_floor.csv").set_index("market")
    f = f.loc[[m for m in ALL if m in f.index]]
    pc = lambda v: "--" if pd.isna(v) else f"{100 * v:.1f}"                  # noqa: E731
    sg = lambda v: "--" if pd.isna(v) else f"{100 * v:+.1f}"                 # noqa: E731
    rows = [
        ("\\multicolumn{%d}{l}{\\emph{30-stock floor, P(halve within 5 years), \\%%}}" % (len(f) + 1), None),
        ("All eligible stocks", lambda r: pc(r.floor30_all)),
        ("100 most traded stocks", lambda r: pc(r.floor30_top100)),
        ("Less volatile half", lambda r: pc(r.floor30_lowvol)),
        ("Start months ex 2007--09", lambda r: pc(r.floor30_exgfc)),
        ("\\multicolumn{%d}{l}{\\emph{Equal-weight market portfolio (bought monthly), annualised}}" % (len(f) + 1), None),
        ("Mean log return (\\%)", lambda r: pc(r.drift_ann)),
        ("Average single-stock volatility (\\%)", lambda r: pc(r.stock_vol_ann)),
        ("Implied average correlation", lambda r: f"{r.implied_corr:.2f}"),
        ("Portfolio volatility (\\%)", lambda r: pc(r.port_vol_ann)),
        ("One-year variance ratio", lambda r: f"{r.vr1y:.2f}"),
        ("P(halve within 5 years), actual (\\%)", lambda r: pc(r.p_actual)),
        ("P(halve), same returns reshuffled (\\%)", lambda r: pc(r.p_iid)),
        ("\\multicolumn{%d}{l}{\\emph{Contribution to India's higher P(halve), percentage points (Shapley)}}" % (len(f) + 1), None),
        ("Drift", lambda r: sg(r.phi_drift)),
        ("Single-stock volatility", lambda r: sg(r.phi_stock_vol)),
        ("Correlation", lambda r: sg(r.phi_corr)),
        ("Sequence of returns", lambda r: sg(r.phi_shape)),
        ("Total gap", lambda r: sg(r.p_model_india - r.p_model_own)),
    ]
    head = " & ".join([""] + [LABEL[m] for m in f.index]) + " \\\\"
    body = []
    for lab, fn in rows:
        if fn is None:
            body.append(("\\addlinespace\n" if body else "") + lab + " \\\\")
        elif lab in ("Drift", "Single-stock volatility", "Correlation", "Sequence of returns", "Total gap"):
            body.append(" & ".join([lab] + ["--" if m == "india" else fn(r) for m, r in zip(f.index, f.itertuples())]) + " \\\\")
        else:
            body.append(" & ".join([lab] + [fn(r) for r in f.itertuples()]) + " \\\\")
    note = ("Top panel: nested random 30-stock equal-weight buy-and-hold portfolios as in Table~\\ref{tab:xmarket}, drawn from all "
            "eligible stocks, from the 100 with the highest median traded value over the previous year, or from the half with "
            "the lower trailing one-year volatility (200 draws per start, so the first row differs slightly from "
            "Table~\\ref{tab:xmarket}). Lower panels: the equal-weight portfolio of all eligible stocks, bought at "
            "each month start and held for the month; its daily log return is written as drift $+$ (average stock volatility "
            "$\\times\\sqrt{\\text{implied correlation}}$) $\\times$ standardised sequence. Reshuffled: the same daily returns in "
            "random order (20 permutations), which removes serial dependence and crash clustering. Shapley: each factor in turn "
            "is set to India's value, averaging over the order; the four contributions add up to the total gap between India "
            "and the market in the five-year halving rate of this portfolio.")
    tex = ["\\begin{table}[!htbp]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}", "\\begin{threeparttable}",
           "\\caption{Why is India's ruin floor higher? Composition, period and a decomposition of the market portfolio.}",
           "\\label{tab:floorwhy}", "\\begin{tabular}{l" + "r" * len(f) + "}", "\\toprule", head, "\\midrule", *body,
           "\\bottomrule", "\\end{tabular}", "\\begin{tablenotes}\\footnotesize", "\\item " + note,
           "\\end{tablenotes}", "\\end{threeparttable}", "\\end{table}"]
    (PROJECT_ROOT / load_config().outputs["tables_dir"] / "paper" / "v6_tab_floor_why.tex").write_text("\n".join(tex) + "\n")
    fit("v6_tab_floor_why", size="\\footnotesize")


LABEL = {"india": "India", "india_survivors": "India, survivors", "brazil": "Brazil", "korea": "Korea",
         "taiwan": "Taiwan", "indonesia": "Indonesia", "south_africa": "S.~Africa", "us": "US"}
INDEX_NAME = {"india": "Nifty 50 TRI", "brazil": "Ibovespa (TR)", "korea": "KOSPI", "taiwan": "TAIEX",
              "indonesia": "JCI", "south_africa": "JSE Top 40", "us": "S\\&P 500 TR"}


def step_latex():
    """Main-text table v6_tab_xmarket and IA table v6_tab_xmarket_detail from xmarket_summary.csv."""
    from ..v5.latex import fit
    s = pd.read_csv(TDIR / "xmarket_summary.csv").set_index("market")
    s = s.loc[[m for m in ALL if m in s.index]]
    pct = lambda v, d=1: "--" if pd.isna(v) else f"{100 * v:.{d}f}"           # noqa: E731
    num = lambda v, d=2: "--" if pd.isna(v) else f"{v:.{d}f}"                # noqa: E731
    pse = lambda v, se: f"{100 * v:+.1f} ({100 * se:.1f})"                    # noqa: E731
    rows = [
        ("\\multicolumn{%d}{l}{\\emph{Sample}}" % (len(s) + 1), None),
        ("Eligible stocks per start (median)", lambda r: f"{r.stocks_per_start:.0f}"),
        ("Five-year start months", lambda r: f"{r.starts:.0f}"),
        ("\\multicolumn{%d}{l}{\\emph{(a) Ruin floor: P(halve within 5 years), \\%%}}" % (len(s) + 1), None),
        ("1 stock", lambda r: pct(r.p50_5y_n1)),
        ("10 stocks", lambda r: pct(r.p50_5y_n10)),
        ("30 stocks", lambda r: pct(r.p50_5y_n30)),
        ("All eligible, equal weight", lambda r: pct(r.p50_5y_ew_all)),
        ("Market index", lambda r: pct(r.p50_5y_index)),
        ("Avg.\\ pairwise corr., calm / crash quarters", lambda r: f"{r.corr_calm:.2f} / {r.corr_crash:.2f}"),
        ("\\multicolumn{%d}{l}{\\emph{(b) Source of ruin: share of 5-year halvings, \\%%}}" % (len(s) + 1), None),
        ("1 stock: index $\\geq$20\\% below peak at hit", lambda r: pct(r.share_n1_hits_idx_down20, 0)),
        ("10 stocks: hit in worst 10\\% of quarters", lambda r: pct(r.share_n10_hits_top10pct_quarters, 0)),
        ("10 stocks: index $\\geq$20\\% below peak at hit", lambda r: pct(r.share_n10_hits_idx_down20, 0)),
        ("\\multicolumn{%d}{l}{\\emph{(c) 20\\%% trailing stop, buy back at old peak; 10 stocks, 5 years}}" % (len(s) + 1), None),
        ("P(halve), buy and hold (\\%)", lambda r: pct(r.bh10_p50)),
        ("P(halve), with rule (\\%)", lambda r: pct(r.stop10_p50)),
        ("Geometric return, rule minus hold (pp, SE)", lambda r: pse(r.stop_minus_bh_geo, r.stop_minus_bh_geo_se)),
        ("\\multicolumn{%d}{l}{\\emph{(d) Has ruin fallen? P(halve within 5 years), \\%%, starts before 2015 / from 2015}}" % (len(s) + 1), None),
        ("1 stock", lambda r: f"{pct(r.pre_n1)} / {pct(r.post_n1)}"),
        ("1 stock, ex 2007--09 / ex 2019--20", lambda r: f"{pct(r.pre_ex_gfc_n1)} / {pct(r.post_ex_covid_n1)}"),
        ("10 stocks", lambda r: f"{pct(r.pre_n10)} / {pct(r.post_n10)}"),
        ("10 stocks, ex 2007--09 / ex 2019--20", lambda r: f"{pct(r.pre_ex_gfc_n10)} / {pct(r.post_ex_covid_n10)}"),
        ("Change, 1 stock (pp, NW SE)", lambda r: pse(r.diff_n1, r.diff_n1_se)),
    ]
    head = " & ".join([""] + [LABEL[m] for m in s.index]) + " \\\\"
    body = []
    for lab, f in rows:
        if f is None:
            body.append(("\\addlinespace\n" if body else "") + lab + " \\\\")
        else:
            body.append(" & ".join([lab] + [f(r) for r in s.itertuples()]) + " \\\\")
    idx = "; ".join(f"{LABEL[m]} {INDEX_NAME[m]}" for m in s.index if m in INDEX_NAME)
    note = ("India: CMIE Prowess, every NSE firm including the 660 that exited (delisting returns as in Section~\\ref{sec:data}). "
            "India, survivors: the same data restricted to the firms still listed in September 2026, with no exits, which is "
            "what a free source such as Yahoo Finance gives. Other markets: Yahoo Finance adjusted closes of the common stocks "
            "listed on the main exchange in December 2026 (US: a random 2,000 of 5,512 NYSE and Nasdaq listings; Brazil: "
            "one share class per firm), so they are survivorship-biased like the India survivors column. Identical engine for "
            "every column: monthly starts from August 2005, eligibility on the previous 252 days (listed on at least 126, "
            "traded on at least 95\\% of them, median traded value at least USD 100,000 in 2026 dollars), equal-weight "
            "buy-and-hold, 300 nested random portfolios per start; the stop rule uses 100 ten-stock portfolios, next-close "
            "fills, 0.2\\% cost per trade and moves proceeds to the index. Crash quarters: index at least 20\\% below its "
            "one-year high. SEs are Newey--West with 60 monthly lags. Indices: " + idx + ". KOSPI, TAIEX, JCI and the JSE "
            "Top 40 are price indices, which understate the index's return but not, in a crash, its drawdown.")
    tex = ["\\begin{table}[!htbp]", "\\centering", "\\small", "\\setlength{\\tabcolsep}{4pt}", "\\begin{threeparttable}",
           "\\caption{Do the India findings hold elsewhere? The same ruin statistics in %s markets.}"
           % ["", "one", "two", "three", "four", "five", "six", "seven", "eight"][len([m for m in s.index if m != "india_survivors"])],
           "\\label{tab:xmarket}", "\\begin{tabular}{l" + "r" * len(s) + "}", "\\toprule", head, "\\midrule", *body,
           "\\bottomrule", "\\end{tabular}", "\\begin{tablenotes}\\footnotesize", "\\item " + note,
           "\\end{tablenotes}", "\\end{threeparttable}", "\\end{table}"]
    out = PROJECT_ROOT / load_config().outputs["tables_dir"] / "paper" / "v6_tab_xmarket.tex"
    out.write_text("\n".join(tex) + "\n")
    fit("v6_tab_xmarket", size="\\footnotesize")


def step_text():
    """Fill paper/templates/sec_xmarket.tex.in with numbers from xmarket_summary.csv (no hand-typed numbers)."""
    s = pd.read_csv(TDIR / "xmarket_summary.csv").set_index("market")
    foreign = [m for m in MARKETS if m in s.index and m != "us"]
    p = lambda v: f"{100 * v:.1f}"                                          # noqa: E731
    p0 = lambda v: f"{100 * v:.0f}"                                         # noqa: E731
    sp = lambda v: f"{100 * v:+.1f}".replace("+", "$+$").replace("-", "$-$")  # noqa: E731
    rng = lambda col, f=p, unit="\\%": f"{f(s.loc[foreign, col].min())}--{f(s.loc[foreign, col].max())}{unit}"  # noqa: E731
    i, j = s.loc["india"], s.loc["india_survivors"]
    nm = {"brazil": "Brazil", "korea": "Korea", "taiwan": "Taiwan", "indonesia": "Indonesia",
          "south_africa": "South Africa", "us": "the US"}
    mk = [m for m in MARKETS if m in s.index]
    rep = {
        "G_N1": f"{100 * (i.p50_5y_n1 - j.p50_5y_n1):.1f}", "P_N1": p(i.p50_5y_n1), "P_N1S": p(j.p50_5y_n1),
        "G_N10": f"{100 * (i.p50_5y_n10 - j.p50_5y_n10):.1f}", "G_N30": f"{100 * (i.p50_5y_n30 - j.p50_5y_n30):.1f}",
        "D_N1S": sp(j.diff_n1), "D_N1": sp(i.diff_n1),
        "FLOOR_RANGE": rng("p50_5y_n30"), "P_N30": p(i.p50_5y_n30), "P_N30S": p(j.p50_5y_n30),
        "EW_RANGE": rng("p50_5y_ew_all"), "EW_IN": p(i.p50_5y_ew_all),
        "CORR_CALM_RANGE": rng("corr_calm", lambda v: f"{v:.2f}", ""),
        "CORR_CRASH_RANGE": rng("corr_crash", lambda v: f"{v:.2f}", ""),
        "N10Q_RANGE": rng("share_n10_hits_top10pct_quarters", p0), "N10Q_IN": p0(i.share_n10_hits_top10pct_quarters),
        "N1DD_RANGE": rng("share_n1_hits_idx_down20", p0), "N1DD_IN": p0(i.share_n1_hits_idx_down20),
        "N1DD_INS": p0(j.share_n1_hits_idx_down20),
        "N1DD_US": p0(s.loc["us", "share_n1_hits_idx_down20"]) if "us" in s.index else "--",
        "STOP_LIST": "; ".join(f"{nm[m]} {p(s.loc[m, 'bh10_p50'])}\\% to {p(s.loc[m, 'stop10_p50'])}\\%" for m in mk)
                     + f" (India {p(i.bh10_p50)}\\% to {p(i.stop10_p50)}\\%)",
        "IDX_BR": p(s.loc["brazil", "p50_5y_index"]), "IDX_TW": p(s.loc["taiwan", "p50_5y_index"]),
        "GEO_LIST": ", ".join(f"{nm[m]} {sp(s.loc[m, 'stop_minus_bh_geo'])} (SE {100 * s.loc[m, 'stop_minus_bh_geo_se']:.1f})"
                              for m in mk),
        "GEO_IN": sp(i.stop_minus_bh_geo), "GEO_INS": sp(j.stop_minus_bh_geo),
    }
    for m, k in (("brazil", "BR"), ("taiwan", "TW"), ("korea", "KR"), ("indonesia", "ID"), ("south_africa", "ZA"),
                 ("us", "US")):
        rep[f"D_{k}"], rep[f"SE_{k}"] = sp(s.loc[m, "diff_n1"]), f"{100 * s.loc[m, 'diff_n1_se']:.1f}"
    if "us" in s.index:
        u = s.loc["us"]
        rep["US_SENTENCE"] = ("the US as a developed-market benchmark. In the US the same statistics give a five-year "
                              f"halving probability of {p(u.p50_5y_n1)}\\% for one stock, {p(u.p50_5y_n10)}\\% for ten and "
                              f"{p(u.p50_5y_n30)}\\% for thirty, against {p(u.p50_5y_index)}\\% for the S\\&P~500")
    else:
        rep["US_SENTENCE"] = "no developed-market benchmark (US prices could not be downloaded in time)"
    fl = pd.read_csv(TDIR / "xmarket_floor.csv").set_index("market")
    ff = [m for m in foreign if m in fl.index]
    fi = fl.loc["india"]
    frng = lambda col, f=p: f"{f(fl.loc[ff, col].min())}--{f(fl.loc[ff, col].max())}"     # noqa: E731
    phi3 = fl.loc[ff, ["phi_drift", "phi_stock_vol", "phi_corr"]].sum(axis=1)
    rep.update({
        "TOP100_IN": p(fi.floor30_top100), "TOP100_US": p(fl.loc["us", "floor30_top100"]), "TOP100_RANGE": frng("floor30_top100") + "\\%",
        "EXGFC_IN": p(fi.floor30_exgfc), "EXGFC_RANGE": frng("floor30_exgfc") + "\\%",
        "DRIFT_IN": p(fi.drift_ann), "DRIFT_RANGE": frng("drift_ann"),
        "SVOL_IN": f"{100 * fi.stock_vol_ann:.0f}", "SVOL_RANGE": frng("stock_vol_ann", lambda v: f"{100 * v:.0f}"),
        "CORR_IN": f"{fi.implied_corr:.2f}", "CORR_RANGE": frng("implied_corr", lambda v: f"{v:.2f}"),
        "PHI3_MIN": sp(phi3.min()), "PHI3_MAX": sp(phi3.max()),
        "SHAPE_RANGE": frng("phi_shape", sp).replace("--", " to "),
        "PACT_IN": p(fi.p_actual), "IID_IN": p(fi.p_iid), "IID_RANGE": frng("p_iid"),
        "VR_IN": f"{fi.vr1y:.2f}", "VR_ID": f"{fl.loc['indonesia', 'vr1y']:.2f}",
        "VR_MR": "--".join(f"{v:.2f}" for v in (fl.loc[["brazil", "korea", "taiwan"], "vr1y"].min(),
                                                 fl.loc[["brazil", "korea", "taiwan"], "vr1y"].max())),
    })
    t = (PROJECT_ROOT / "paper" / "templates" / "sec_xmarket.tex.in").read_text()
    for k, v in rep.items():
        t = t.replace(f"__{k}__", v)
    assert "__" not in t.replace("\\_\\_", ""), [w for w in t.split() if "__" in w]
    (PROJECT_ROOT / load_config().outputs["tables_dir"] / "paper" / "v6_sec_xmarket.tex").write_text(t)


if __name__ == "__main__":
    steps = [a for a in sys.argv[1:] if a in ("build", "run", "tables", "latex", "text", "floor")] or ["build", "run", "tables", "latex", "text"]
    mk = [a for a in sys.argv[1:] if a in ALL] or ALL
    for st in steps:
        {"build": lambda m: [build(x) for x in m], "run": step_run, "tables": step_tables,
         "latex": lambda m: step_latex(), "text": lambda m: step_text(), "floor": step_floor}[st](mk)
