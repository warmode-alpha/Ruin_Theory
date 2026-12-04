"""Where does ruin come from? Four diagnostics on the same survivorship-free paths (no hedging, no tax).

  cluster    Does ruin cluster in time? Per start month P(halve) for one stock and ten stocks; share of all
             halvings that come from the worst 10% of start months; calendar months of the first-passage
             dates; how much of each halving the market explains (beta x Nifty log return at the hit date).
  surv       Does NSE surveillance entry (ASM / GSM / trade-for-trade) cause the collapse or flag it? Event study
             around a fresh entry (no measure in the prior 252 trading days): price path from -252 to +252 days,
             share of the peak-to-trough loss already taken before entry, and abnormal return after entry against
             a matched unflagged stock (same entry date, nearest prior-year return within the same size tercile).
  saturate   How many stocks before ruin stops falling? Nested random equal-weight portfolios n = 1..50
             (300 per start month), P(halve) at 1, 5 and 10 years, against the all-stock equal-weight portfolio and
             the Nifty 50. Average pairwise correlation of daily returns in calm and crash quarters.
  regime     Has ruin changed? P(halve) for start months before 2015 against 2015 onward, raw and market-adjusted
             (the stock's wealth relative to the Nifty 50 TRI halves), with Newey-West standard errors.

Usage: python -m ruin.v5.ruin_structure [run|surv|tables|paper]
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

log = logging.getLogger(__name__)
G = Hm.G
SIZES = (1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50)
HORIZ = (1, 3, 5, 10)
N_DRAWS = 300
BREAK = pd.Timestamp("2015-01-01")


def _first_hit(W, level=0.5):
    hit = W <= level
    any_ = hit.any(axis=0)
    return any_, np.where(any_, hit.argmax(axis=0), -1)


def run_start(s):
    cal, P, PF, I, last_obs, col = G["cal"], G["P"], G["PF"], G["I"], G["last_obs"], G["col"]
    i0 = cal.get_loc(s)
    if i0 < 260:
        return None
    feas = [T for T in HORIZ if i0 + 252 * T <= len(cal) - 1 and np.isfinite(I[i0:i0 + 252 * T + 1]).all()]
    if not feas:
        return None
    js_all = np.array([col[t] for t in G["by_start"][s] if t in col and np.isfinite(P[i0, col[t]])])
    rm = np.diff(np.log(I[i0 - 252:i0 + 1]))
    rs = np.diff(np.log(PF[i0 - 252:i0 + 1, js_all]), axis=0)
    rs = np.where(np.isfinite(rs), rs, 0.0)
    beta_all = ((rs - rs.mean(0)) * (rm - rm.mean())[:, None]).sum(0) / ((rm - rm.mean()) ** 2).sum()
    agg, hits = [], []
    rng = np.random.default_rng([20261203, i0])
    for T in feas:
        H = 252 * T
        ok = last_obs[js_all] >= i0 + H
        js, beta = js_all[ok], beta_all[ok]
        if len(js) < 60:
            continue
        W = PF[i0:i0 + H + 1, js] / PF[i0, js]
        WI = I[i0:i0 + H + 1] / I[i0]
        h1, k1 = _first_hit(W)
        hrel, _ = _first_hit(W / WI[:, None])
        idd = WI / np.maximum.accumulate(WI)
        row = {"start_date": s, "T": T, "n_stocks": len(js), "p50_n1": h1.mean(), "p50_rel_n1": hrel.mean(),
               "nifty_p50": float(WI.min() <= 0.5), "nifty_ret": WI[-1] - 1, "nifty_maxdd": 1 - idd.min(),
               "ew_all_p50": float(W.mean(1).min() <= 0.5)}
        picks = np.stack([rng.permutation(len(js))[:50] for _ in range(N_DRAWS)])
        cs = np.cumsum(W.astype(np.float32)[:, picks], axis=2)
        for n in SIZES:
            mins = (cs[:, :, n - 1] / n).min(axis=0)
            row[f"p50_n{n}"] = float((mins <= 0.5).mean())
            row[f"p70_n{n}"] = float((mins <= 0.3).mean())
        agg.append(row)
        if T in (1, 5):
            # ten-stock portfolio hit dates (first 10 of each permutation)
            W10 = cs[:, :, 9] / 10
            h10, k10 = _first_hit(W10)
            for k in k10[h10]:
                hits.append({"start_date": s, "T": T, "n": 10, "hit_date": cal[i0 + k], "beta": np.nan,
                             "log_total": float(np.log(0.5)), "log_mkt": float(np.log(WI[k])),
                             "nifty_dd_at_hit": float(1 - idd[k])})
            for j in np.where(h1)[0]:
                k = k1[j]
                hits.append({"start_date": s, "T": T, "n": 1, "j": int(js[j]), "hit_date": cal[i0 + k],
                             "beta": float(beta[j]), "log_total": float(np.log(W[k, j])),
                             "log_mkt": float(np.log(WI[k])), "nifty_dd_at_hit": float(1 - idd[k])})
    return agg, hits


def _corr_by_quarter():
    """Average pairwise correlation of daily log returns among eligible stocks, per 63-day block."""
    PF, I, cal = G["PF"], G["I"], G["cal"]
    rows = []
    starts = pd.DatetimeIndex(sorted(G["by_start"]))
    for i in range(300, len(cal) - 63, 63):
        m = starts.searchsorted(cal[i], "right") - 1
        js = np.array([G["col"][t] for t in G["by_start"][starts[m]] if t in G["col"]])
        r = np.diff(np.log(PF[i:i + 64, js]), axis=0)
        good = np.isfinite(r).all(0) & (np.nanstd(r, 0) > 0)
        r = r[:, good]
        if r.shape[1] < 50:
            continue
        z = (r - r.mean(0)) / r.std(0)
        N = z.shape[1]
        rho = (N * z.mean(1).var() - 1) / (N - 1)
        nret = I[i + 63] / I[i] - 1
        dd = 1 - I[i + 63] / np.nanmax(I[max(0, i - 252):i + 64])
        rows.append({"date": cal[i], "avg_corr": rho, "nifty_q_ret": nret, "nifty_dd": dd, "n": N})
    return pd.DataFrame(rows)


def step_run():
    cfg = load_config()
    starts = Hm.build_inputs(cfg)
    G["PF"] = pd.DataFrame(G["P"]).ffill().to_numpy()
    with mp.get_context("fork").Pool(4) as pool:
        res = [r for r in pool.map(run_start, starts, chunksize=1) if r]
    agg = pd.DataFrame([a for r in res for a in r[0]])
    hits = pd.DataFrame([h for r in res for h in r[1]])
    proc = cfg.data.processed_dir
    agg.to_parquet(proc / "v5_ruin_structure_per_start.parquet", index=False)
    hits.to_parquet(proc / "v5_ruin_structure_hits.parquet", index=False)
    _corr_by_quarter().to_parquet(proc / "v5_ruin_structure_corr.parquet", index=False)
    print(agg.shape, hits.shape)


# ---------------------------------------------------------------------------
# surveillance event study
# ---------------------------------------------------------------------------
def step_surv():
    from ..data import external as X
    cfg = load_config()
    starts = Hm.build_inputs(cfg)
    PF = pd.DataFrame(G["P"]).ffill().to_numpy()
    obs = pd.read_parquet(cfg.data.processed_dir / "adj_close_wide_observed.parquet")
    obs = obs.reindex(index=G["cal"], columns=list(G["col"])).to_numpy(float)
    cal, I, col = G["cal"], G["I"], G["col"]
    chars = pd.read_parquet(cfg.data.processed_dir / "v4_chars.parquet")
    sv, _ = X.load("surveillance")
    sv = X.attach_ticker(sv)
    iv = X.surveillance_intervals(sv[sv["ticker"].notna()].assign(id=lambda d: d["ticker"]))
    iv = iv[iv["id"].isin(col)].sort_values(["id", "start"])
    # trading-day index of every interval
    iv["i_start"] = cal.searchsorted(iv["start"])
    iv["i_end"] = cal.searchsorted(iv["end"].fillna(cal[-1]))
    flagged_days = {}
    for t, g in iv.groupby("id"):
        flagged_days[t] = list(zip(g["i_start"], g["i_end"]))

    def under(t, a, b):
        return any(s0 <= b and e0 >= a for s0, e0 in flagged_days.get(t, []))

    st = pd.DatetimeIndex(sorted(G["by_start"]))
    rows = []
    for t, g in iv.groupby("id"):
        for _, e in g.iterrows():
            d = e["i_start"]
            if d < 300 or d + 252 >= len(cal):
                continue
            if under(t, d - 252, d - 1):          # not a fresh entry
                continue
            m = st[st.searchsorted(cal[d], "right") - 1]
            if t not in set(G["by_start"][m]):     # liquid, eligible universe only
                continue
            j = col[t]
            p = PF[d - 252:d + 253, j]
            if not np.isfinite(p[:253]).all():
                continue
            last_real = np.where(np.isfinite(obs[:, j]))[0].max()
            p0 = p[252]
            path = p / p0
            ipath = I[d - 252:d + 253] / I[d]
            pk = int(np.argmax(p[:253]))
            trough = np.nanmin(p[pk:])
            tot = np.log(trough / p[pk])
            pre = np.log(p0 / p[pk])
            rows.append({"ticker": t, "measure": e["measure"], "entry": cal[d], "j": j, "d": d,
                         "ret_pre_252": path[0] ** -1 - 1, "ret_pre_63": p0 / p[189] - 1,
                         "ret_post_5": path[257] - 1, "ret_post_21": path[273] - 1,
                         "ret_post_126": path[378] - 1, "ret_post_252": path[504] - 1,
                         "nifty_post_252": ipath[504] - 1, "nifty_pre_252": 1 / ipath[0] - 1,
                         "log_peak_to_trough": tot, "log_peak_to_entry": pre,
                         "pre_share": pre / tot if tot < -1e-6 else np.nan,
                         "exited_within_252": last_real <= d + 252,
                         **{f"path_{k}": path[252 + k] for k in range(-252, 253, 21)}})
    ev = pd.DataFrame(rows)
    # matched control: same entry date, same size tercile at the month, nearest prior-year return, never
    # under a measure in [-252, +252]
    ch = chars.set_index(["start_date", "ticker"])
    ctrl = []
    for _, e in ev.iterrows():
        d, m = e["d"], st[st.searchsorted(e["entry"], "right") - 1]
        pool_t = [u for u in G["by_start"][m] if u in col and u != e["ticker"] and not under(u, d - 252, d + 252)]
        cj = np.array([col[u] for u in pool_t])
        r = PF[d, cj] / PF[d - 252, cj] - 1
        try:
            rk = ch.loc[(m, e["ticker"]), "mcap_rank"]
            rks = ch.reindex([(m, u) for u in pool_t])["mcap_rank"].to_numpy()
            nu = np.nanmax(rks)
            same = np.floor(3 * rks / (nu + 1)) == np.floor(3 * rk / (nu + 1))
        except KeyError:
            same = np.ones(len(cj), bool)
        okc = np.isfinite(r) & same & np.isfinite(PF[d + 252, cj])
        if not okc.any():
            ctrl.append({})
            continue
        k = np.nanargmin(np.where(okc, np.abs(r - e["ret_pre_252"]), np.inf))
        c = cj[k]
        ctrl.append({"ctrl_pre_252": r[k], **{f"ctrl_post_{h}": PF[d + h, c] / PF[d, c] - 1 for h in (5, 21, 126, 252)}})
    ev = pd.concat([ev.reset_index(drop=True), pd.DataFrame(ctrl)], axis=1)
    ev.to_parquet(cfg.data.processed_dir / "v5_surv_events.parquet", index=False)
    print(ev.shape)


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------
def _nw_diff(y, post, lag):
    y = np.asarray(y, float)
    post = np.asarray(post, bool)
    d = y[post].mean() - y[~post].mean()
    # regression of y on a post dummy, NW SE of the slope via the influence function
    x = post.astype(float) - post.mean()
    u = (y - y.mean() - d * x) * x / (x ** 2).mean()
    return d, newey_west_se(u, lag)


def _cluster_boot_se(x, cluster, B=4000, seed=20261203):
    """Bootstrap SE of a mean, resampling clusters (entry months) to allow for events that bunch in time."""
    if len(x) < 5:
        return np.nan
    rng = np.random.default_rng(seed)
    cl = pd.Series(x).groupby(cluster)
    sums, cnts = cl.sum().to_numpy(), cl.size().to_numpy()
    k = len(sums)
    idx = rng.integers(0, k, size=(B, k))
    return float((sums[idx].sum(1) / cnts[idx].sum(1)).std())


def step_tables():
    cfg = load_config()
    proc = cfg.data.processed_dir
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"] / "v5"
    agg = pd.read_parquet(proc / "v5_ruin_structure_per_start.parquet")
    hits = pd.read_parquet(proc / "v5_ruin_structure_hits.parquet")
    corr = pd.read_parquet(proc / "v5_ruin_structure_corr.parquet")
    ev = pd.read_parquet(proc / "v5_surv_events.parquet")
    out = {}

    # ---- 1. clustering --------------------------------------------------------------------------
    cl = []
    for T in (1, 5):
        a = agg[agg["T"] == T].sort_values("start_date")
        for n in (1, 10):
            p = a[f"p50_n{n}"].to_numpy()
            top = np.sort(p)[::-1][: max(1, int(round(0.1 * len(p))))]
            X = np.column_stack([np.ones(len(a)), a["nifty_maxdd"]])
            b = np.linalg.lstsq(X, p, rcond=None)[0]
            r2 = 1 - ((p - X @ b) ** 2).sum() / ((p - p.mean()) ** 2).sum()
            h = hits[(hits["T"] == T) & (hits["n"] == n)]
            hm = h.drop_duplicates(["j", "hit_date"] if n == 1 else ["start_date", "hit_date"])
            byq = hm.groupby(hm["hit_date"].dt.to_period("Q")).size()
            nq = (cal_quarters := pd.period_range(agg["start_date"].min(), agg["start_date"].max() + pd.DateOffset(years=T), freq="Q")).size
            topq = byq.sort_values(ascending=False)
            share_top10q = topq.iloc[: int(round(0.1 * nq))].sum() / byq.sum()
            mkt_share = np.clip(h["beta"] * h["log_mkt"] / h["log_total"], -1, 2) if n == 1 else h["log_mkt"] / h["log_total"]
            cl.append({"T": T, "n": n, "starts": len(a), "mean_p50": p.mean(), "min_p50": p.min(), "max_p50": p.max(),
                       "cv_p50": p.std() / p.mean(), "share_halvings_worst10pct_starts": top.sum() / p.sum(),
                       "r2_on_nifty_maxdd": r2, "slope_on_nifty_maxdd": b[1],
                       "share_hits_in_top10pct_quarters": share_top10q,
                       "top_quarters": ", ".join(f"{q} ({v / byq.sum():.0%})" for q, v in topq.iloc[:5].items()),
                       "median_mkt_share_of_loss": float(np.nanmedian(mkt_share)),
                       "share_hits_mkt_explains_half": float((mkt_share >= 0.5).mean()),
                       "share_hits_nifty_down20": float((h["nifty_dd_at_hit"] >= 0.2).mean())})
    out["cluster"] = pd.DataFrame(cl)

    # ---- 3. surveillance ---------------------------------------------------------------------------
    sv = []
    ev = ev[ev["ctrl_post_252"].notna()].reset_index(drop=True)   # events with a matched control
    for meas, e in [("all", ev)] + list(ev.groupby(ev["measure"].str.replace("_LT", "").str.replace("_ST", ""))):
        dh = (e["ret_post_252"] <= -0.5).astype(float) - (e["ctrl_post_252"] <= -0.5).astype(float)
        dse = _cluster_boot_se(dh.to_numpy(), e["entry"].dt.to_period("M").to_numpy())
        ab = {h: e[f"ret_post_{h}"] - e[f"ctrl_post_{h}"] for h in (5, 21, 126, 252)}
        sv.append({"measure": meas, "events": len(e), "median_ret_pre_252": e["ret_pre_252"].median(),
                   "median_ret_pre_63": e["ret_pre_63"].median(), "median_ret_post_252": e["ret_post_252"].median(),
                   "median_peak_to_trough": np.expm1(e["log_peak_to_trough"].median()),
                   "median_pre_share": e["pre_share"].median(), "share_loss_pre_pooled":
                   e["log_peak_to_entry"].sum() / e["log_peak_to_trough"].sum(),
                   **{f"mean_abn_{h}": ab[h].mean() for h in ab}, **{f"median_abn_{h}": ab[h].median() for h in ab},
                   **{f"se_abn_{h}": ab[h].std() / np.sqrt(ab[h].notna().sum()) for h in ab},
                   "share_halve_after_entry": float((e["ret_post_252"] <= -0.5).mean()),
                   "ctrl_share_halve_after": float((e["ctrl_post_252"] <= -0.5).mean()),
                   "diff_halve_after": dh.mean(), "diff_halve_after_se": dse,
                   "share_exited_within_1y": e["exited_within_252"].mean()})
    out["surv"] = pd.DataFrame(sv)
    pc = [c for c in ev.columns if c.startswith("path_")]
    out["surv_path"] = pd.DataFrame({"day": [int(c[5:]) for c in pc], "median_price_rel_entry": ev[pc].median().to_numpy(),
                                     "mean_log_price_rel_entry": np.log(ev[pc]).mean().to_numpy()})

    # ---- 5. saturation ------------------------------------------------------------------------------
    sat = []
    for T in (1, 5, 10):
        a = agg[agg["T"] == T]
        r = {"T": T, "starts": len(a), "ew_all": a["ew_all_p50"].mean(), "nifty": a["nifty_p50"].mean()}
        for n in SIZES:
            r[f"n{n}"] = a[f"p50_n{n}"].mean()
        floor = r["n50"]
        r["n_within_1pp_of_n50"] = next(n for n in SIZES if r[f"n{n}"] - floor <= 0.01)
        r["n_within_10pct_of_n1_gap"] = next(n for n in SIZES if r[f"n{n}"] - floor <= 0.1 * (r["n1"] - floor))
        sat.append(r)
    out["saturation"] = pd.DataFrame(sat)
    crash = corr["nifty_dd"] >= 0.20
    calm, cr = corr.loc[~crash, "avg_corr"].mean(), corr.loc[crash, "avg_corr"].mean()
    n90 = lambda rho: (1 - rho) / (0.1 * rho)                               # noqa: E731
    out["corr"] = pd.DataFrame([{"quarters_calm": int((~crash).sum()), "quarters_crash": int(crash.sum()),
                                 "avg_corr_calm": calm, "avg_corr_crash": cr,
                                 "n_for_90pct_var_benefit_calm": n90(calm), "n_for_90pct_var_benefit_crash": n90(cr),
                                 "corr_with_nifty_q_ret": corr[["avg_corr", "nifty_q_ret"]].corr().iloc[0, 1]}])

    # ---- 8. regimes ---------------------------------------------------------------------------------
    rg = []
    for T in (1, 3, 5):
        a = agg[agg["T"] == T].sort_values("start_date")
        post = (a["start_date"] >= BREAK).to_numpy()
        for name, cols in [("1 stock", "p50_n1"), ("1 stock, vs Nifty", "p50_rel_n1"), ("10 stocks", "p50_n10"),
                           ("all-stock EW", "ew_all_p50"), ("Nifty 50", "nifty_p50")]:
            d, se = _nw_diff(a[cols], post, 12 * T)
            rg.append({"T": T, "series": name, "pre_starts": int((~post).sum()), "post_starts": int(post.sum()),
                       "pre": a.loc[~post, cols].mean(), "post": a.loc[post, cols].mean(), "diff": d, "se": se,
                       "pre_ex_gfc": a.loc[~post & ~a["start_date"].between("2007-01-01", "2009-03-31"), cols].mean(),
                       "post_ex_covid": a.loc[post & ~a["start_date"].between("2019-01-01", "2020-03-31"), cols].mean()})
    out["regime"] = pd.DataFrame(rg)

    for k, v in out.items():
        v.to_csv(tdir / f"ruin_structure_{k}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 60, "display.max_colwidth", 80):
        for k, v in out.items():
            print(f"\n=== {k}")
            print(v.round(3).T.to_string() if k in ("cluster", "surv", "saturation", "corr") else v.round(3).to_string(index=False))


def step_paper():
    """LaTeX tables and the surveillance figure for the paper (main text: surveillance events, ruin floor;
    Internet Appendix: clustering, regimes)."""
    from ..plots import CAT, DOUBLE, GRID, INK2, plt, save, style
    from ..tables import write
    cfg = load_config()
    tdir = PROJECT_ROOT / cfg.outputs["tables_dir"] / "v5"
    sv = pd.read_csv(tdir / "ruin_structure_surv.csv").set_index("measure")
    sat = pd.read_csv(tdir / "ruin_structure_saturation.csv").set_index("T")
    corr = pd.read_csv(tdir / "ruin_structure_corr.csv").iloc[0]
    cl = pd.read_csv(tdir / "ruin_structure_cluster.csv")
    rg = pd.read_csv(tdir / "ruin_structure_regime.csv")
    pf = lambda x, d=1: "--" if pd.isna(x) else f"{x * 100:.{d}f}"          # noqa: E731

    # surveillance event study
    rows = {}
    for m, lab in (("all", "All fresh entries"), ("ASM", "ASM (short or long term)"), ("T2T", "Trade-for-trade")):
        q = sv.loc[m]
        rows[lab] = {"Events": f"{int(q['events'])}",
                     "Return, year before": pf(q["median_ret_pre_252"]),
                     "Return, 3 months before": pf(q["median_ret_pre_63"]),
                     "Loss before entry (share)": pf(q["share_loss_pre_pooled"], 0),
                     "Halve in year after": pf(q["share_halve_after_entry"]),
                     "Matched stock halves": pf(q["ctrl_share_halve_after"]),
                     "Difference": f"{q['diff_halve_after'] * 100:.1f} ({q['diff_halve_after_se'] * 100:.1f})",
                     "Abnormal return, year after: median": pf(q["median_abn_252"]),
                     "mean (SE)": f"{q['mean_abn_252'] * 100:.1f} ({q['se_abn_252'] * 100:.1f})"}
    df = pd.DataFrame(rows).T
    df.index.name = "Measure"
    write(df.T, cfg, "v5_tab_surv_events", "Does surveillance entry cause the collapse or flag it? Event study of "
          "fresh entries into NSE surveillance measures (\\%).", "tab:survevents",
          "Fresh entry: a liquid, eligible stock enters ASM, GSM or trade-for-trade (T2T) with no measure in force in "
          "the previous 252 trading days; circulars from January 2013. Returns are medians of total returns relative "
          "to the entry-date close. Loss before entry: pooled share of the log peak-to-trough loss (peak in the year "
          "before entry, trough before day +252) already taken at entry. Matched stock: same entry date and "
          "market-cap tercile, nearest prior-year return, not under any measure from day $-252$ to $+252$. "
          "Difference: flagged minus matched probability of a 50\\% fall within a year after entry; standard error "
          "from a bootstrap over entry months. Abnormal return: flagged minus matched one-year return. GSM has only "
          "two liquid fresh entries and is included in All.")
    # ruin floor
    rows = {}
    for n in (1, 2, 3, 5, 10, 15, 20, 30, 50):
        rows[f"{n} stock{'s' if n > 1 else ''}"] = {f"{T} year{'s' if T > 1 else ''}": pf(sat.loc[T, f"n{n}"]) for T in (1, 5, 10)}
    rows["All eligible stocks, equal weight"] = {f"{T} year{'s' if T > 1 else ''}": pf(sat.loc[T, "ew_all"]) for T in (1, 5, 10)}
    rows["Nifty 50 TRI"] = {f"{T} year{'s' if T > 1 else ''}": pf(sat.loc[T, "nifty"]) for T in (1, 5, 10)}
    rows["Stocks to come within 1 point of 50 stocks"] = {f"{T} year{'s' if T > 1 else ''}": f"{int(sat.loc[T, 'n_within_1pp_of_n50'])}" for T in (1, 5, 10)}
    df = pd.DataFrame(rows).T
    df.index.name = "Portfolio"
    write(df, cfg, "v5_tab_floor", "The ruin floor: probability that an equal-weight portfolio halves within the "
          "horizon, by number of stocks (\\%).", "tab:floor",
          f"Nested random equal-weight buy-and-hold portfolios (300 per start month; the $n$-stock portfolio holds the "
          f"first $n$ of 50 random eligible stocks), averaged over monthly start dates; {int(sat.loc[1, 'starts'])}, "
          f"{int(sat.loc[5, 'starts'])} and {int(sat.loc[10, 'starts'])} start months at one, five and ten years. "
          f"Average pairwise correlation of daily returns among eligible stocks: {corr['avg_corr_calm']:.2f} in "
          f"{int(corr['quarters_calm'])} calm quarters and {corr['avg_corr_crash']:.2f} in {int(corr['quarters_crash'])} "
          f"quarters with the Nifty 50 at least 20\\% below its one-year high.")
    # clustering (IA)
    rows = {}
    for _, q in cl.iterrows():
        k = (f"{int(q['T'])} year{'s' if q['T'] > 1 else ''}", "1 stock" if q["n"] == 1 else "10 stocks")
        rows[k] = {"P(halve)": pf(q["mean_p50"]), "Range": f"{pf(q['min_p50'], 0)}--{pf(q['max_p50'], 0)}",
                   "Worst 10% starts": pf(q["share_halvings_worst10pct_starts"], 0),
                   "Worst 10% quarters": pf(q["share_hits_in_top10pct_quarters"], 0),
                   "R2": f"{q['r2_on_nifty_maxdd']:.2f}",
                   "Nifty down 20%+": pf(q["share_hits_nifty_down20"], 0),
                   "Market share": pf(q["median_mkt_share_of_loss"], 0)}
    df = pd.DataFrame(rows).T
    df.index.names = ["Horizon", "Portfolio"]
    write(df, cfg, "v5_tab_cluster", "Does ruin cluster in time? (\\%)", "tab:cluster",
          "P(halve): mean over monthly start dates; Range: across start dates. Worst 10\\% starts: share of all halvings contributed by "
          "the 10\\% of start months with the highest P(halve). Hit dates: calendar quarter of the first passage "
          "(each stock counted once per date); Worst 10\\% quarters: share in the 10\\% of quarters with most hits. "
          "R2: start-month P(halve) regressed on the Nifty 50 maximum drawdown over the window. Nifty down 20\\%+: "
          "share of halvings at which the Nifty is at least 20\\% below its running peak since purchase. "
          "Market share: median over halvings of beta (252 days before "
          "purchase; 1 for portfolios) times the Nifty log return to the hit date, over the log loss at the hit. "
          "Most frequent hit quarters, one stock, five years: " + cl.loc[(cl["T"] == 5) & (cl["n"] == 1), "top_quarters"].iloc[0]
          + "; ten stocks: " + cl.loc[(cl["T"] == 5) & (cl["n"] == 10), "top_quarters"].iloc[0] + ".")
    # regimes (IA)
    rows = {}
    for _, q in rg.iterrows():
        rows[(f"{int(q['T'])} year{'s' if q['T'] > 1 else ''}", q["series"])] = {
            "Before 2015": pf(q["pre"]), "2015 on": pf(q["post"]), "Diff. (SE)": f"{q['diff'] * 100:.1f} ({q['se'] * 100:.1f})",
            "Before, ex 2007-09": pf(q["pre_ex_gfc"]), "After, ex 2019-20": pf(q["post_ex_covid"])}
    df = pd.DataFrame(rows).T
    df.index.names = ["Horizon", "Portfolio"]
    write(df, cfg, "v5_tab_regime", "Has ruin changed since 2015? Probability of halving by start date (\\%).",
          "tab:regime", f"Start months before January 2015 ({int(rg['pre_starts'].iloc[0])}) against January 2015 on "
          "(the post sample shortens with the horizon). 1 stock vs Nifty: the stock's wealth relative to the Nifty 50 "
          "TRI halves. Newey--West standard errors with $12T$ lags. Ex 2007--09: start months from January 2007 to "
          "March 2009 removed; ex 2019--20: start months from January 2019 to March 2020 removed.")
    from .latex import fit
    for nm in ("v5_tab_regime", "v5_tab_cluster", "v5_tab_surv_events", "v5_tab_floor"):
        fit(nm)
    # figure: median price path around entry
    ev = pd.read_parquet(cfg.data.processed_dir / "v5_surv_events.parquet")
    ev = ev[ev["ctrl_post_252"].notna()]
    pc = [c for c in ev.columns if c.startswith("path_")]
    days = np.array([int(c[5:]) for c in pc])
    style()
    fig, ax = plt.subplots(figsize=(DOUBLE * 0.62, 3.0))
    for i, (lab, e) in enumerate((("ASM", ev[ev["measure"].str.startswith("ASM")]), ("Trade-for-trade", ev[ev["measure"] == "T2T"]))):
        ax.plot(days, ev.loc[e.index, pc].median().to_numpy(), color=CAT[i], lw=1.6, label=f"{lab} (n = {len(e)})")
    ax.axvline(0, color=GRID, lw=0.8)
    ax.axhline(1, color=GRID, lw=0.8)
    ax.set_xlabel("Trading days relative to entry")
    ax.set_ylabel("Median price / price at entry")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, cfg, "fig_v5_surv_path")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for st in sys.argv[1:] or ["run", "surv", "tables", "paper"]:
        {"run": step_run, "surv": step_surv, "tables": step_tables, "paper": step_paper}[st]()
