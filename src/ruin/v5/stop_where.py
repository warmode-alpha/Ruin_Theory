"""How much return do stops give up, and where should a stop be placed? (no tax)

  cost      Return given up by trailing and fixed stops (10-50%), proceeds to T-bills or the Nifty 50 TRI, one stock
            and ten stocks, 1/5/10 years, on four measures (mean, median, geometric, CE at RRA 2). Read from the
            stop-sweep per-start file (python -m ruin.v5.stop_sweep run).
  stocks    Per-stock paths from every monthly start date. Rules: hold; 20% and 35% absolute trailing stop into the
            Nifty; 20% absolute stop with buy-back at the old peak; 20% stop into T-bills; 20% trailing stop on the
            stock's price RELATIVE to the Nifty 50 TRI, and relative to its sector's equal-weight index (both into
            the Nifty). Characteristics at purchase: size class, sector (Prowess industry group), trend (price vs
            200-day average), 12-1 month momentum, 12-month return relative to the Nifty and to the sector,
            trailing volatility, and the market's trend (Nifty vs its 200-day average).
            Because a ten-stock equal-weight buy-and-hold portfolio's terminal wealth is the average of its stocks',
            the mean change in a stock's terminal wealth from a stop is exactly its contribution to portfolio return.
  wf        Walk-forward rule map: at each cut-off, for each characteristic, keep the stop only in segments where it
            raised mean terminal wealth on past start dates; apply it to 100 random ten-stock portfolios per start
            in the next two years and compare with no stops and stops on every stock.

Group-company (business group) membership is not in the Prowess export, so it is not tested.

  dist      Whole distribution of outcomes for 100 random ten-stock portfolios per start: no stop, 20% stop into the
            Nifty, and the same with buy-back at the old peak; percentiles, skew, kurtosis and a density chart.

Usage: python -m ruin.v5.stop_where [stocks|wf|dist|tables]
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..empirical import newey_west_se
from . import hedges as Hm
from . import stop_rules as SR
from .latex import fit

log = logging.getLogger(__name__)
G = Hm.G
COST = 0.002
N_DRAWS = 100
HZ = (1, 3, 5)

RULES = {
    "hold": None,
    "trail 20% to Nifty": dict(k=0.20, ref="abs", dest="nifty", reentry=False),
    "trail 35% to Nifty": dict(k=0.35, ref="abs", dest="nifty", reentry=False),
    "trail 20% to Nifty, buy back at peak": dict(k=0.20, ref="abs", dest="nifty", reentry=True),
    "trail 20% to T-bills": dict(k=0.20, ref="abs", dest="cash", reentry=False),
    "trail 20% relative to Nifty": dict(k=0.20, ref="index", dest="nifty", reentry=False),
    "trail 20% relative to sector": dict(k=0.20, ref="sector", dest="nifty", reentry=False),
}
FEATURES = ["size", "sector", "trend", "momentum", "rs_index", "rs_sector", "volatility", "market"]
SECTOR_PREFIX = [  # Prowess industry-group code prefixes -> sector (longest prefix wins)
    ("01010111", "Food & agriculture"), ("01010115", "Textiles"), ("01010120", "Chemicals"),
    ("01010125", "Consumer goods"), ("01010130", "Building materials"), ("01010135", "Metals"),
    ("01010140", "Machinery & electronics"), ("01010145", "Auto & transport equipment"),
    ("01010150", "Other manufacturing"), ("01010160", "Other manufacturing"), ("010102", "Energy, mining & power"),
    ("010103", "Energy, mining & power"), ("01010401", "Services"), ("01010404", "Trading"),
    ("01010405", "Transport & telecom"), ("01010406", "Transport & telecom"), ("01010408", "IT"),
    ("01010415", "Services"), ("01010435", "Services"), ("010106", "Construction & real estate"),
    ("010201", "Banks"), ("0102", "Other financials"), ("011", "Other manufacturing")]


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def _sectors(cfg):
    import zipfile
    raw = cfg.data.raw_dir if hasattr(cfg.data, "raw_dir") else PROJECT_ROOT / "data" / "raw"
    z = zipfile.ZipFile(raw / "prowess" / "prowess_export_20261129.zip")
    name = next(n for n in z.namelist() if n.endswith("_1_5_20261129_200225_dat.txt"))
    d = pd.read_csv(z.open(name), sep="|", dtype=str, usecols=["co_code", "co_industry_gp_code"])
    u = pd.read_csv(cfg.data.reference_dir / "prowess_universe.csv", dtype=str)
    m = u.merge(d, on="co_code", how="left")

    def lab(code, ind):
        if ind == "Drugs & pharmaceuticals":
            return "Pharma"
        if not isinstance(code, str):
            return "Unknown"
        for p, s in sorted(SECTOR_PREFIX, key=lambda x: -len(x[0])):
            if code.startswith(p):
                return s
        return "Unknown"
    return {t: lab(c, i) for t, c, i in zip(m["ticker"], m["co_industry_gp_code"], m["industry"])}


def setup(cfg):
    starts = SR.setup(cfg)
    P, PF, cal = G["P"], G["PF"], G["cal"]
    sec = _sectors(cfg)
    names = sorted(set(sec.values()))
    G["sec_names"] = names
    tick = list(G["col"])
    sj = np.array([names.index(sec.get(t, "Unknown")) for t in tick])
    G["sec_of"] = sj
    # sector equal-weight index from daily returns of every stock with a price (ffilled after exit is excluded)
    r = np.diff(np.log(PF), axis=0)
    r = np.where(np.isfinite(r) & np.isfinite(P[1:]), r, np.nan)
    r = np.clip(r, -0.5, 0.5)
    SEC = np.ones((len(cal), len(names)))
    for k in range(len(names)):
        rk = np.nanmean(np.where((sj == k)[None, :], r, np.nan), axis=1)
        SEC[1:, k] = np.exp(np.nancumsum(np.nan_to_num(rk)))
    G["SEC"] = SEC
    ch = pd.read_parquet(cfg.data.processed_dir / "v4_chars.parquet")
    G["bucket"] = {(s, t): b for s, t, b in zip(ch["start_date"], ch["ticker"], ch["bucket"])}
    return starts


def sim(i0, H, cur, rule):
    """Daily value of each stock slot (start 1) under a stop rule."""
    PF, OFz, TRAD, I, C, SEC = G["PF"], G["OFz"], G["TRAD"], G["I"], G["cash"], G["SEC"]
    S = len(cur)
    vals = np.empty((H + 1, S))
    if rule is None:
        vals[:] = PF[i0:i0 + H + 1, cur] / PF[i0, cur]
        return vals
    D = I if rule["dest"] == "nifty" else C
    sj = G["sec_of"][cur]

    def ref(d):
        if rule["ref"] == "abs":
            return 1.0
        if rule["ref"] == "index":
            return I[d]
        return SEC[d, sj]
    units = 1.0 / PF[i0, cur]
    inpos = np.ones(S, bool)
    out_units = np.zeros(S)
    peak = PF[i0, cur] / ref(i0)
    exit_peak = np.full(S, np.inf)
    pend_sell = np.zeros(S, bool)
    pend_buy = np.zeros(S, bool)
    vals[0] = 1.0
    k = rule["k"]
    for t in range(1, H + 1):
        d = i0 + t
        ps = pend_sell & TRAD[d, cur]
        if ps.any():
            idx = np.where(ps)[0]
            out_units[idx] = units[idx] * PF[d, cur[idx]] * OFz[d, cur[idx]] * (1 - COST) / D[d]
            inpos[idx] = False
            pend_sell[idx] = False
            exit_peak[idx] = peak[idx]
        pb = pend_buy & TRAD[d, cur]
        if pb.any():
            idx = np.where(pb)[0]
            units[idx] = out_units[idx] * D[d - 1] * (1 - COST) / (PF[d, cur[idx]] * OFz[d, cur[idx]])
            inpos[idx] = True
            out_units[idx] = 0.0
            pend_buy[idx] = False
            r_ = ref(d)
            peak[idx] = PF[d, cur[idx]] * OFz[d, cur[idx]] / (r_ if np.isscalar(r_) else r_[idx])
        px = PF[d, cur]
        vals[t] = np.where(inpos, units * px, out_units * D[d])
        sig = px / ref(d)
        peak = np.where(inpos, np.maximum(peak, sig), peak)
        pend_sell |= inpos & (sig <= (1 - k) * peak)
        if rule["reentry"]:
            pend_buy |= ~inpos & ~pend_buy & (sig >= exit_peak)
    return vals


def _features(i0, s, js):
    PF, I, SEC, cal = G["PF"], G["I"], G["SEC"], G["cal"]
    tick = np.array(list(G["col"]))[js]
    sj = G["sec_of"][js]
    ma = np.nanmean(PF[i0 - 200:i0 + 1, js], axis=0)
    ret12 = PF[i0, js] / PF[i0 - 252, js] - 1
    sret12 = SEC[i0, sj] / SEC[i0 - 252, sj] - 1
    return pd.DataFrame({
        "ticker": tick, "size": [G["bucket"].get((s, t), "Unknown") for t in tick],
        "sector": [G["sec_names"][k] for k in sj],
        "trend_x": PF[i0, js] / ma, "mom_x": PF[i0 - 21, js] / PF[i0 - 252, js] - 1,
        "rsi_x": ret12 - (I[i0] / I[i0 - 252] - 1), "rss_x": ret12 - sret12, "vol_x": G["RVS"][i0, js],
        "market": "Nifty above 200-day average" if I[i0] > np.mean(I[i0 - 200:i0 + 1]) else "Nifty below 200-day average"})


def run_start_stocks(s):
    cal, last_obs, col = G["cal"], G["last_obs"], G["col"]
    i0 = cal.get_loc(s)
    if i0 < 260:
        return None
    Ts = [T for T in HZ if i0 + 252 * T <= len(cal) - 1]
    if not Ts:
        return None
    H = 252 * max(Ts)
    js = np.array([col[t] for t in G["by_start"][s] if t in col and np.isfinite(G["P"][i0, col[t]])
                   and last_obs[col[t]] >= i0 + H])
    if len(js) < 10:
        return None
    f = _features(i0, s, js)
    f["start_date"] = s
    for name, rule in RULES.items():
        V = sim(i0, H, js, rule)
        for T in Ts:
            h = 252 * T
            f[f"W{T}|{name}"] = V[h].astype(np.float32)
            f[f"min{T}|{name}"] = V[:h + 1].min(axis=0).astype(np.float32)
    return f


def step_stocks():
    cfg = load_config()
    starts = setup(cfg)
    with mp.get_context("fork").Pool(4) as pool:
        res = [r for r in pool.map(run_start_stocks, starts, chunksize=1) if r is not None]
    df = pd.concat(res, ignore_index=True)
    df.to_parquet(cfg.data.processed_dir / "v5_stop_where_stocks.parquet", index=False)
    print(df.shape)


def segments(df):
    """Discrete segments, terciles within each start date."""
    out = df[["start_date", "size", "sector", "market"]].copy()
    out["size"] = out["size"].where(out["size"].isin(["Large", "Mid", "Small", "Micro"]), "Unknown")
    out["trend"] = np.where(df["trend_x"] >= 1, "above 200-day average", "below 200-day average")
    for c, lab, names in (("mom_x", "momentum", ("low", "middle", "high")),
                          ("rsi_x", "rs_index", ("weak vs Nifty", "middle", "strong vs Nifty")),
                          ("rss_x", "rs_sector", ("weak vs sector", "middle", "strong vs sector")),
                          ("vol_x", "volatility", ("low", "middle", "high"))):
        q = df.groupby("start_date")[c].rank(pct=True)
        out[lab] = np.select([q <= 1 / 3, q <= 2 / 3], names[:2], names[2])
        out.loc[df[c].isna(), lab] = "Unknown"
    return out


# ---------------------------------------------------------------------------
# walk-forward rule map on ten-stock portfolios
# ---------------------------------------------------------------------------
WF_RULES = ("trail 20% to Nifty", "trail 20% to Nifty, buy back at peak")
CUTS = range(2012, 2023, 2)
T_WF = 3


def _choose(train, rule, T):
    """Per feature: segments in which the stop raised mean terminal wealth on the training start dates."""
    d = train[f"W{T}|{rule}"] - train[f"W{T}|hold"]
    keep = {}
    for ftr in FEATURES:
        m = d.groupby(train[ftr]).mean()
        keep[ftr] = set(m[m > 0].index)
    return keep


def run_start_wf(arg):
    s, plan = arg
    cal, last_obs, col = G["cal"], G["last_obs"], G["col"]
    i0 = cal.get_loc(s)
    H = 252 * T_WF
    if i0 < 260 or i0 + H > len(cal) - 1:
        return []
    js = np.array([col[t] for t in G["by_start"][s] if t in col and np.isfinite(G["P"][i0, col[t]])
                   and last_obs[col[t]] >= i0 + H])
    if len(js) < 10:
        return []
    f = _features(i0, s, js)
    seg = segments(f.assign(start_date=s))
    rng = np.random.default_rng([20261203, 5, i0])
    picks = np.stack([rng.choice(len(js), 10, replace=False) for _ in range(N_DRAWS)])
    Vh = sim(i0, H, js, None)
    rows = []
    for rule in WF_RULES:
        Vs = sim(i0, H, js, RULES[rule])
        sel = {"no stops": np.zeros(len(js), bool), "stop on every stock": np.ones(len(js), bool)}
        for ftr in FEATURES:
            sel[f"by {ftr}"] = seg[ftr].isin(plan[rule][ftr]).to_numpy()
        for lab, m in sel.items():
            V = np.where(m[None, :], Vs, Vh)[:, picks].mean(axis=2)
            rows.append({"start_date": s, "rule": rule, "selection": lab, "share_stopped": m.mean(),
                         **Hm.metrics(V, T_WF)})
    return rows


def step_wf():
    cfg = load_config()
    starts = setup(cfg)
    df = pd.read_parquet(cfg.data.processed_dir / "v5_stop_where_stocks.parquet")
    df = pd.concat([df, segments(df).drop(columns=["start_date", "size", "sector", "market"])], axis=1)
    jobs, plans = [], []
    for c in CUTS:
        cut = pd.Timestamp(f"{c}-01-01")
        tr = df[df["start_date"] + pd.DateOffset(years=T_WF) <= cut]
        tr = tr[tr[f"W{T_WF}|hold"].notna()]
        plan = {r: _choose(tr, r, T_WF) for r in WF_RULES}
        plans.append({"cutoff": c, **{f"{r} | {k}": "; ".join(sorted(map(str, v))) for r in WF_RULES for k, v in plan[r].items()}})
        jobs += [(s, plan) for s in starts if cut <= s < cut + pd.DateOffset(years=2)]
    with mp.get_context("fork").Pool(4) as pool:
        res = pool.map(run_start_wf, jobs, chunksize=1)
    out = pd.DataFrame([r for a in res for r in a])
    out.to_parquet(cfg.data.processed_dir / "v5_stop_where_wf.parquet", index=False)
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"] / "v5"
    pd.DataFrame(plans).T.to_csv(tdir / "stop_where_wf_plans.csv")
    print(out.shape)


# ---------------------------------------------------------------------------
# distribution of outcomes for random ten-stock portfolios
# ---------------------------------------------------------------------------
DIST_RULES = ("hold", "trail 20% to Nifty", "trail 20% to Nifty, buy back at peak")


def run_start_dist(s):
    cal, last_obs, col = G["cal"], G["last_obs"], G["col"]
    i0 = cal.get_loc(s)
    Ts = [T for T in HZ if i0 + 252 * T <= len(cal) - 1]
    if i0 < 260 or not Ts:
        return None
    H = 252 * max(Ts)
    js = np.array([col[t] for t in G["by_start"][s] if t in col and np.isfinite(G["P"][i0, col[t]])
                   and last_obs[col[t]] >= i0 + H])
    if len(js) < 10:
        return None
    rng = np.random.default_rng([20261203, 6, i0])
    picks = np.stack([rng.choice(len(js), 10, replace=False) for _ in range(N_DRAWS)])
    out = []
    for name in DIST_RULES:
        V = sim(i0, H, js, RULES[name])[:, picks].mean(axis=2)
        for T in Ts:
            v = V[:252 * T + 1]
            dd = 1 - (v / np.maximum.accumulate(v, axis=0)).min(axis=0)
            out.append(pd.DataFrame({"start_date": s, "T": T, "rule": name, "draw": np.arange(N_DRAWS),
                                     "W": v[-1].astype(np.float32), "min_W": v.min(axis=0).astype(np.float32),
                                     "max_dd": dd.astype(np.float32)}))
    return pd.concat(out)


def step_dist():
    cfg = load_config()
    starts = setup(cfg)
    with mp.get_context("fork").Pool(4) as pool:
        res = [r for r in pool.map(run_start_dist, starts, chunksize=1) if r is not None]
    df = pd.concat(res, ignore_index=True)
    df.to_parquet(cfg.data.processed_dir / "v5_stop_dist.parquet", index=False)
    print(df.shape)


def dist_tables(cfg):
    from scipy import stats
    from ..plots import CAT, DOUBLE, GRID, INK2, plt, save, style
    from ..tables import write
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"] / "v5"
    df = pd.read_parquet(cfg.data.processed_dir / "v5_stop_dist.parquet")
    df["cagr"] = df["W"].astype(float) ** (1 / df["T"]) - 1
    rows = []
    for (T, rule), g in df.groupby(["T", "rule"]):
        x = g["cagr"].to_numpy()
        lw = np.log(g["W"].astype(float).to_numpy())
        q = np.percentile(x, [1, 5, 25, 50, 75, 95, 99])
        rows.append({"T": T, "rule": rule, "portfolios": len(x), "starts": g["start_date"].nunique(),
                     "mean": x.mean(), "sd": x.std(), **{f"p{p}": v for p, v in zip((1, 5, 25, 50, 75, 95, 99), q)},
                     "min": x.min(), "max": x.max(), "skew": stats.skew(x), "excess_kurtosis": stats.kurtosis(x),
                     "skew_logW": stats.skew(lw), "exkurt_logW": stats.kurtosis(lw),
                     "p_loss": float((g["W"] < 1).mean()), "p_halve": float((g["min_W"] <= 0.5).mean()),
                     "p_double": float((g["W"] >= 2).mean()), "median_max_dd": float(g["max_dd"].median()),
                     "p95_max_dd": float(g["max_dd"].quantile(0.95)),
                     # tail vs a normal with the same mean and SD
                     "p_below_normal_p1": float((x < x.mean() + stats.norm.ppf(0.01) * x.std()).mean()),
                     "p_above_normal_p99": float((x > x.mean() + stats.norm.ppf(0.99) * x.std()).mean())})
    r = pd.DataFrame(rows)
    r.to_csv(tdir / "stop_dist.csv", index=False)
    pf = lambda v, d=1: f"{v * 100:.{d}f}"                                  # noqa: E731
    rows = {}
    lab = {"hold": "No stop", "trail 20% to Nifty": "20% stop to Nifty", "trail 20% to Nifty, buy back at peak": "20% stop, buy back at peak"}
    for T in (1, 5):
        for rule in DIST_RULES:
            q = r[(r["T"] == T) & (r["rule"] == rule)].iloc[0]
            rows[(f"{T} year{'s' if T > 1 else ''}", lab[rule])] = {
                "Mean": pf(q["mean"]), "Median": pf(q["p50"]), "1st pct": pf(q["p1"]), "5th": pf(q["p5"]),
                "25th": pf(q["p25"]), "75th": pf(q["p75"]), "95th": pf(q["p95"]), "99th": pf(q["p99"]),
                "Worst": pf(q["min"]), "Best": pf(q["max"]), "Skew": f"{q['skew']:.2f}", "Ex. kurt.": f"{q['excess_kurtosis']:.1f}",
                "P(loss)": pf(q["p_loss"], 0), "P(halve)": pf(q["p_halve"], 1)}
    t = pd.DataFrame(rows).T
    t.index.names = ["Horizon", "Rule"]
    write(t, cfg, "v5_tab_stop_dist", "The whole distribution: annualised return of random ten-stock portfolios with "
          "and without a 20\\% trailing stop (\\% a year; P in \\%).", "tab:stopdist",
          "100 random equal-weight ten-stock portfolios from every monthly start date, pooled; outcomes from "
          "overlapping start dates share market paths. P(loss): ends below the amount invested; P(halve): total "
          "wealth touches half the amount invested at a daily close. Skew and excess kurtosis of the annualised "
          "return; a normal distribution has both equal to zero. No tax; 0.2\\% cost; next-open fills.")
    fit("v5_tab_stop_dist", size=r"\scriptsize")
    # figure: density of 5-year annualised return, and of 1-year return
    style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 3.0))
    for ax, T in zip(axes, (1, 5)):
        lo, hi = (-0.6, 1.2) if T == 1 else (-0.25, 0.55)
        grid_ = np.linspace(lo, hi, 400)
        for i, rule in enumerate(DIST_RULES):
            x = df[(df["T"] == T) & (df["rule"] == rule)]["cagr"].to_numpy()
            kde = stats.gaussian_kde(x, bw_method=0.08)
            ax.plot(grid_ * 100, kde(grid_) / 100, color=CAT[i], lw=1.5, label=lab[rule])
            ax.axvline(np.median(x) * 100, color=CAT[i], lw=0.7, ls=":")
        x = df[(df["T"] == T) & (df["rule"] == "hold")]["cagr"].to_numpy()
        ax.plot(grid_ * 100, stats.norm.pdf(grid_, x.mean(), x.std()) / 100, color=INK2, lw=0.9, ls="--",
                label="Normal, same mean and SD as no stop")
        ax.axvline(0, color=GRID, lw=0.8)
        ax.set_title(f"{T}-year window")
        ax.set_xlabel("Annualised return (%)")
        ax.set_yticks([])
    axes[0].set_ylabel("Density")
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    return save(fig, cfg, "fig_v5_stop_dist")


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def _nw_mean(x_by_start, T):
    x = x_by_start.sort_index().to_numpy()
    return x.mean(), newey_west_se(x - x.mean(), 12 * T) if len(x) > 5 else np.nan


def step_tables():
    from ..tables import write
    cfg = load_config()
    proc = cfg.data.processed_dir
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"] / "v5"
    pf = lambda x, d=1: "--" if pd.isna(x) else f"{x * 100:.{d}f}"          # noqa: E731

    # ---- 1. cost of stops -------------------------------------------------------------------------
    sw = pd.read_parquet(proc / "v5_stop_sweep_per_start.parquet")
    rows = []
    for (T, n), g in sw.groupby(["T", "n"]):
        b = g[g["rule"] == "base"].set_index("start_date")
        for (rule, lvl, rv), h in g[g["rule"] != "base"].groupby(["rule", "level", "reinvest"]):
            h = h.set_index("start_date").loc[b.index.intersection(h["start_date"])]
            bb = b.loc[h.index]
            cg = lambda x: x.mean() ** (1 / T) - 1                          # noqa: E731
            d_geo = (h["mlog"] - bb["mlog"]) / T
            rows.append({"T": T, "n": n, "rule": rule, "level": lvl, "proceeds": rv, "starts": len(h),
                         "d_mean": cg(h["mean"]) - cg(bb["mean"]),
                         "d_median": np.exp(np.log(h["median"]).mean() / T) - np.exp(np.log(bb["median"]).mean() / T),
                         "d_geo": d_geo.mean(), "d_geo_se": newey_west_se((d_geo - d_geo.mean()).to_numpy(), 12 * T),
                         "d_ce2": cg(h["ce2"]) - cg(bb["ce2"]), "p50": h["p50"].mean(), "p50_hold": bb["p50"].mean(),
                         "hold_mean": cg(bb["mean"]), "hold_median": np.exp(np.log(bb["median"]).mean() / T) - 1,
                         "hold_geo": np.exp(bb["mlog"].mean() / T) - 1})
    cost = pd.DataFrame(rows)
    cost.to_csv(tdir / "stop_cost.csv", index=False)
    rows = {}
    for n in (1, 10):
        for rv in ("cash", "nifty"):
            for lvl in (0.10, 0.20, 0.35):
                r = {}
                for T in (1, 5, 10):
                    q = cost[(cost["T"] == T) & (cost["n"] == n) & (cost["rule"] == "trailing") & (cost["level"].round(2) == lvl)
                             & (cost["proceeds"] == rv)]
                    if q.empty:
                        continue
                    q = q.iloc[0]
                    r[f"{T}y mean"] = f"{q['d_mean'] * 100:+.1f}"
                    r[f"{T}y median"] = f"{q['d_median'] * 100:+.1f}"
                    r[f"{T}y geometric"] = f"{q['d_geo'] * 100:+.1f}"
                rows[("1 stock" if n == 1 else "10 stocks", f"trail {lvl:.0%} to {'T-bills' if rv == 'cash' else 'Nifty'}")] = r
    df = pd.DataFrame(rows).T
    df.index.names = ["Portfolio", "Stop"]
    hold = cost.drop_duplicates(["T", "n"]).set_index(["n", "T"])
    write(df, cfg, "v5_tab_stop_cost", "Return given up by trailing stops: change in annual growth rate relative to "
          "holding, by return measure (percentage points a year).", "tab:stopcost",
          "Holding earns (mean / median / geometric, \\%): " + "; ".join(
              f"{n} stock{'s' if n > 1 else ''} {T}y {pf(hold.loc[(n, T), 'hold_mean'])} / {pf(hold.loc[(n, T), 'hold_median'])} / "
              f"{pf(hold.loc[(n, T), 'hold_geo'])}" for n in (1, 10) for T in (1, 5, 10))
          + ". Mean: $(E W_T)^{1/T}-1$; median: from the median terminal wealth; geometric: $\\exp(E\\log W_T/T)-1$. "
          "Stops observed at a close and filled at the next tradable open (circuit locks), 0.2\\% cost, no re-entry, "
          "no tax. Every eligible stock for one stock; 300 random portfolios for ten.")
    fit("v5_tab_stop_cost", size=r"\footnotesize")

    # ---- 2. where do stops help? -----------------------------------------------------------------
    df = pd.read_parquet(proc / "v5_stop_where_stocks.parquet")
    seg = segments(df)
    for c in ["trend", "momentum", "rs_index", "rs_sector", "volatility"]:
        df[c] = seg[c]
    df["size"] = seg["size"]
    T = 5
    rows = []
    d5 = df[df[f"W{T}|hold"].notna()]
    for rule in [r for r in RULES if r != "hold"]:
        dW = d5[f"W{T}|{rule}"] - d5[f"W{T}|hold"]
        dP = (d5[f"min{T}|{rule}"] <= 0.5).astype(float) - (d5[f"min{T}|hold"] <= 0.5).astype(float)
        for ftr in ["all"] + FEATURES:
            key = pd.Series("all", index=d5.index) if ftr == "all" else d5[ftr]
            for val in sorted(key.unique()):
                m = key == val
                if m.sum() < 300 or val == "Unknown":
                    continue
                ps = dW[m].groupby(d5.loc[m, "start_date"]).mean()
                pp = dP[m].groupby(d5.loc[m, "start_date"]).mean()
                mu, se = _nw_mean(ps, T)
                rows.append({"T": T, "rule": rule, "feature": ftr, "segment": val, "paths": int(m.sum()),
                             "starts": len(ps), "d_wealth_mean": mu, "d_wealth_se": se,
                             "d_wealth_median": float(dW[m].median()), "share_helped": float((dW[m] > 0).mean()),
                             "d_p50": pp.mean(), "p50_hold": float((d5.loc[m, f"min{T}|hold"] <= 0.5).mean()),
                             "hold_wealth": float(d5.loc[m, f"W{T}|hold"].mean())})
    seg_t = pd.DataFrame(rows)
    seg_t.to_csv(tdir / "stop_where_segments.csv", index=False)
    # compact table: one rule (trail 20% to Nifty) by segment, with the relative stops alongside
    rows = {}
    base = seg_t[seg_t["rule"] == "trail 20% to Nifty"]
    lab = {"all": "All stocks", "size": "Size", "trend": "Trend", "momentum": "12-1 momentum", "rs_index": "vs Nifty, 12m",
           "rs_sector": "vs sector, 12m", "volatility": "Volatility", "market": "Market", "sector": "Sector"}
    for _, q in base.iterrows():
        alt = {r: seg_t[(seg_t["rule"] == r) & (seg_t["feature"] == q["feature"]) & (seg_t["segment"] == q["segment"])]
               for r in ("trail 20% to Nifty, buy back at peak", "trail 20% relative to Nifty", "trail 20% relative to sector")}
        rows[(lab[q["feature"]], q["segment"])] = {
            "Holding P(halve)": pf(q["p50_hold"], 0),
            "Stop: wealth change (SE)": f"{q['d_wealth_mean'] * 100:+.0f} ({q['d_wealth_se'] * 100:.0f})",
            "P(halve) change": f"{q['d_p50'] * 100:+.0f}",
            "Buy back at peak": f"{alt['trail 20% to Nifty, buy back at peak']['d_wealth_mean'].iloc[0] * 100:+.0f}",
            "Relative to Nifty": f"{alt['trail 20% relative to Nifty']['d_wealth_mean'].iloc[0] * 100:+.0f}",
            "Relative to sector": f"{alt['trail 20% relative to sector']['d_wealth_mean'].iloc[0] * 100:+.0f}"}
    t = pd.DataFrame(rows).T
    t.index.names = ["Characteristic at purchase", "Segment"]
    write(t, cfg, "v5_tab_stop_where", "Where does a stop help? Change in a stock's five-year terminal wealth (\\% of "
          "the amount invested) and in its probability of halving (percentage points) from a 20\\% trailing stop, "
          "by characteristic at purchase.", "tab:stopwhere",
          "Every eligible stock from every monthly start date with a five-year window. Stop: 20\\% below the running "
          "peak, proceeds to the Nifty 50 TRI. Wealth change: mean over start dates of the average change in terminal "
          "wealth per rupee invested; in an equal-weight buy-and-hold portfolio this is the stock's contribution to "
          "portfolio return. Newey--West SE with 60 lags. Buy back at peak: same stop, buys the stock back after it "
          "closes at its pre-stop peak. Relative to Nifty / sector: the 20\\% trailing stop is applied to the stock's "
          "price divided by the Nifty 50 TRI or by its sector's equal-weight index. Terciles are formed within each "
          "start date. Sector: Prowess industry group. Group-company membership is not available.")
    fit("v5_tab_stop_where", size=r"\scriptsize")

    # ---- 3. walk-forward ------------------------------------------------------------------------------
    wf = pd.read_parquet(proc / "v5_stop_where_wf.parquet")
    rows = []
    for rule, g in wf.groupby("rule"):
        b = g[g["selection"] == "no stops"].set_index("start_date")
        for sel, h in g.groupby("selection"):
            h = h.set_index("start_date").loc[b.index]
            d = (h["mlog"] - b["mlog"]) / T_WF
            rows.append({"rule": rule, "selection": sel, "test_starts": len(h), "share_stopped": h["share_stopped"].mean(),
                         "cagr_geo": np.exp(h["mlog"].mean() / T_WF) - 1, "d_geo": d.mean(),
                         "d_geo_se": newey_west_se((d - d.mean()).to_numpy(), 12 * T_WF), "p50": h["p50"].mean()})
    wsum = pd.DataFrame(rows)
    wsum.to_csv(tdir / "stop_where_wf.csv", index=False)
    rows = {}
    for _, q in wsum.iterrows():
        rows[(q["rule"].replace("trail 20% to Nifty", "20% stop").replace(", buy back at peak", ", buy back"), q["selection"])] = {
            "Stocks with a stop": pf(q["share_stopped"], 0), "Geometric return": pf(q["cagr_geo"]),
            "Diff. vs no stops (SE)": "--" if q["selection"] == "no stops" else f"{q['d_geo'] * 100:+.1f} ({q['d_geo_se'] * 100:.1f})",
            "P(halve)": pf(q["p50"])}
    t = pd.DataFrame(rows).T
    t.index.names = ["Rule", "Where the stop is placed"]
    write(t, cfg, "v5_tab_stop_where_wf", "Walk-forward test of placing stops by characteristic: ten-stock portfolios, "
          "three-year windows (\\% a year; P(halve) in \\%).", "tab:stopwherewf",
          "At each cut-off year 2012, 2014, ..., 2022 and for each characteristic, the stop is kept only for stocks in "
          "segments where it raised mean three-year terminal wealth on start dates whose window ended before the "
          "cut-off; portfolios formed in the next two years apply it to their members in those segments. 100 random "
          "ten-stock portfolios per start date; Newey--West SE with 36 lags.")
    fit("v5_tab_stop_where_wf", size=r"\footnotesize")
    dist_tables(cfg)
    with pd.option_context("display.width", 250, "display.max_rows", 400, "display.max_colwidth", 60):
        c = cost[(cost["rule"] == "trailing") & cost["level"].round(2).isin([0.1, 0.2, 0.35])]
        print(c.round(4).to_string(index=False))
        print(seg_t[seg_t["rule"].isin(["trail 20% to Nifty", "trail 20% to Nifty, buy back at peak", "trail 20% relative to Nifty", "trail 20% relative to sector", "trail 20% to T-bills"])].round(3).to_string(index=False))
        print(wsum.round(4).to_string(index=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for st in sys.argv[1:] or ["stocks", "wf", "dist", "tables"]:
        {"stocks": step_stocks, "wf": step_wf, "dist": step_dist, "tables": step_tables}[st]()
