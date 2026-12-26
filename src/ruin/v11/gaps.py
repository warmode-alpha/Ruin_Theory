"""v11: tests that close the referee gaps listed in paper/lit/positioning_2026-12.md.

Usage: python -m ruin.v11.gaps regime delist delist_rerun multiple postcrisis forecast forecast_single
(needs `python -m ruin download` and `clean --skip-audit`; `regime` needs only committed CSVs)

regime    In-sample model / realised P(halving) for portfolios with and without 2007-08 start dates,
          drift-matched and zero-drift. The model probability of a portfolio does not depend on the start
          date, so the split only changes the realised rate. Models are still fitted to full histories that
          include 2008.
delist    Indian evidence on delisting returns. Firms that stop trading on NSE for non-merger reasons but
          keep trading on BSE reveal what a holder could still get: BSE price k trading months after the last
          NSE trade / the BSE price on (or up to 5 trading days before) that last NSE trade. Total-return
          index built exactly as for NSE (prowess_source.build_long).
multiple  Touch / end multiple, P(min W <= b) / P(W_H <= b), against a GBM with matched drift, GBM with zero
          drift and block bootstraps of the same portfolios.
forecast  One out-of-sample design for both trailing windows (2 and 3 years) on common start dates, split
          by start period, for portfolios (single stocks are stable: v4 Table). Settles why v4 (3-year window, from Aug 2008) and v10 (2-year, from Aug 2007) differ.
"""
from __future__ import annotations

import logging
import sys

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..rng import get_rng

log = logging.getLogger(__name__)
TAB = PROJECT_ROOT / "outputs" / "tables"
OUT = TAB / "v11"
GFC = (pd.Timestamp("2007-01-01"), pd.Timestamp("2008-12-31"))


def regime():
    z = pd.read_csv(TAB / "v4" / "zero_drift_comparison.csv")
    key = ["barrier_loss", "T", "n"]
    ex = pd.read_csv(TAB / "empirical_pruin_ex_gfc.csv")[key + ["p_ruin"]].rename(columns={"p_ruin": "p_emp_ex"})
    z = z[z["n"] > 1].merge(ex, on=key)
    z["ratio_ex"] = z["p_model"] / z["p_emp_ex"].where(z["p_emp_ex"] >= 0.005)
    z[key + ["model", "p_model", "p_emp", "p_emp_ex", "ratio", "ratio_ex"]].to_csv(OUT / "regime_split.csv", index=False)
    print(z[z.barrier_loss == 0.5].pivot_table(index=["T", "n"], columns="model", values=["ratio", "ratio_ex"]).round(2).T.to_string())


def delist():
    from ..data.prowess_source import PRICE_COLS, _p, build_long
    cfg = load_config()
    ex = pd.read_csv(cfg.data.reference_dir / "prowess_exits.csv", parse_dates=["last_date"])
    ex = ex[ex["exited"] & ~ex["exit_class"].isin(["merger", "voluntary_delisting"])]
    path = _p(cfg, "price_parquet_dir") / "prices_BSE.parquet"
    raw = pd.read_parquet(path, columns=PRICE_COLS, filters=[("co_code", "in", ex["co_code"].tolist())])
    raw = raw[raw["closing_price"].notna()]
    tick = pd.Series({c: str(c) for c in raw["co_code"].unique()})
    long, _ = build_long(cfg, raw, tick)
    g = dict(list(long.groupby("co_code")))
    elig = pd.read_parquet(cfg.data.processed_dir / "eligibility.parquet")
    ever = set(elig.loc[elig["eligible"], "ticker"])
    rows = []
    for r in ex.itertuples():
        row = {"co_code": r.co_code, "ticker": r.ticker, "exit_class": r.exit_class, "last_nse": r.last_date,
               "ever_eligible": r.ticker in ever, "bse_after": False}
        d = g.get(r.co_code)
        if d is not None:
            s = d.set_index("date")["adj_close"].sort_index()
            before, after = s[s.index <= r.last_date], s[s.index > r.last_date]
            if len(before) and (r.last_date - before.index[-1]).days <= 10 and len(after):
                p0 = before.iloc[-1]
                row.update(bse_after=True, first_after_days=(after.index[0] - r.last_date).days, n_after=len(after),
                           ret_first=after.iloc[0] / p0 - 1, ret_last=after.iloc[-1] / p0 - 1,
                           last_after_days=(after.index[-1] - r.last_date).days)
                for m in (21, 63, 126, 252):
                    row[f"ret_{m}"] = after.iloc[m - 1] / p0 - 1 if len(after) >= m else np.nan
        rows.append(row)
    d = pd.DataFrame(rows)
    d.drop(columns=["ticker"]).to_csv(OUT / "delisting_bse.csv", index=False)
    summ = []
    for lab, x in (("all", d), ("ever_eligible", d[d["ever_eligible"]])):
        for c in ("ret_first", "ret_21", "ret_63", "ret_126", "ret_252", "ret_last"):
            v = x[c].dropna()
            rng = get_rng(cfg.seed, "v11_delist", lab, c)
            bs = v.to_numpy()[rng.integers(0, len(v), (4000, len(v)))].mean(axis=1) if len(v) else [np.nan]
            summ.append({"sample": lab, "n_exits": len(x), "n_bse": int(x["bse_after"].sum()), "measure": c, "n": len(v),
                         "mean": v.mean(), "lo": np.quantile(bs, .025), "hi": np.quantile(bs, .975),
                         "median": v.median(), "p25": v.quantile(.25), "p75": v.quantile(.75),
                         "share_below_-30": (v < -.3).mean()})
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "delisting_summary.csv", index=False)
    print(d["exit_class"].value_counts().to_string()); print(s.round(3).to_string())


def _bse_after(cfg):
    """{ticker: BSE relative price path after the last NSE trade, 1.0 = BSE price at that trade}."""
    from ..data.prowess_source import PRICE_COLS, _p, build_long
    ex = pd.read_csv(cfg.data.reference_dir / "prowess_exits.csv", parse_dates=["last_date"])
    ex = ex[ex["exited"] & ~ex["exit_class"].isin(["merger", "voluntary_delisting"])]
    raw = pd.read_parquet(_p(cfg, "price_parquet_dir") / "prices_BSE.parquet", columns=PRICE_COLS,
                          filters=[("co_code", "in", ex["co_code"].tolist())])
    raw = raw[raw["closing_price"].notna()]
    long, _ = build_long(cfg, raw, pd.Series({c: str(c) for c in raw["co_code"].unique()}))
    out = {}
    for r in ex.itertuples():
        s = long.loc[long["co_code"] == r.co_code].set_index("date")["adj_close"].sort_index()
        b, a = s[s.index <= r.last_date], s[s.index > r.last_date]
        if len(b) and len(a) and (r.last_date - b.index[-1]).days <= 10:
            out[r.ticker] = a / b.iloc[-1]
    return out


def delist_rerun():
    """Ruin with post-exit values from BSE where they exist. Exited firms without BSE trading, and BSE
    paths that also stop, get delta = -30% (bse_30) or -100% (bse_100, the worst case)."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as ex:
        res = pd.concat(ex.map(_delist_variant, (-.3, -1.0)))
    base = pd.read_csv(TAB / "empirical_pruin.csv").assign(variant="base")
    old = pd.read_csv(TAB / "empirical_pruin_delisting_sensitivity.csv")
    res = pd.concat([base, old[old["variant"] == "delta_other=-1"], res])
    res.to_csv(OUT / "delisting_rerun.csv", index=False)
    print((res.pivot_table(index=["barrier_loss", "T", "n"], columns="variant", values="p_ruin") * 100).round(1).to_string())


def _delist_variant(fill):
    from .. import empirical as E
    from ..data.prowess_source import extend_exited
    cfg = load_config()
    obs = pd.read_parquet(cfg.data.processed_dir / "adj_close_wide_observed.parquet")
    elig = pd.read_parquet(cfg.data.processed_dir / "eligibility.parquet")
    exits = pd.read_csv(cfg.data.reference_dir / "prowess_exits.csv", parse_dates=["last_date"])
    wide = extend_exited(obs, exits, delta_other=fill)[0]
    for t, rel in _bse_after(cfg).items():
        if t not in wide:
            continue
        L = obs[t].last_valid_index()
        path = (obs.at[L, t] * rel).reindex(wide.index[wide.index > L]).ffill().fillna(obs.at[L, t])
        if (wide.index[-1] - rel.index[-1]).days > 31:          # BSE trading stopped too
            path[path.index > rel.index[-1]] *= 1 + fill
        wide.loc[path.index, t] = path
    stock, port = E.run(cfg, wide, elig)
    s = E.summarise(E.per_start_shares(stock, port, cfg.ruin.barrier_losses), wide.index)
    return s.assign(variant=f"bse_{abs(fill) * 100:.0f}")


def _paths_prob(dm, H, L, n_paths, rng):
    """Stationary bootstrap of one series: running minimum and end value of cumulative log returns."""
    n = len(dm)
    pos = rng.integers(0, n, n_paths)
    cum, mn = np.zeros(n_paths), np.zeros(n_paths)
    snaps = {}
    for t in range(1, max(H) + 1):
        cum += dm[pos]
        np.minimum(mn, cum, out=mn)
        if t in H:
            snaps[t] = (mn <= np.log(.5)).mean(), (cum <= np.log(.5)).mean()
        new = rng.random(n_paths) < 1 / L
        pos = np.where(new, rng.integers(0, n, n_paths), (pos + 1) % n)
    return snaps


def multiple(n_ports=300, n_paths=2000):
    from scipy.stats import norm
    from ..model_pipeline import log_returns, sample_portfolios
    from ..v4.forecast import gbm_fp
    cfg = load_config()
    elig = pd.read_parquet(cfg.data.processed_dir / "eligibility.parquet")
    R = log_returns(cfg)
    emp = pd.read_csv(TAB / "empirical_pruin.csv").set_index(["barrier_loss", "T", "n"])
    emp_ex = pd.read_csv(TAB / "empirical_pruin_ex_gfc.csv").set_index(["barrier_loss", "T", "n"])
    Hs = {T: 252 * T for T in (1, 3, 5)}
    rows = []
    for n in (1, 3, 5, 10):
        rng = get_rng(cfg.seed, "v11_multiple", n)
        acc = {k: {T: [] for T in Hs} for k in ("gbm_drift", "gbm_zero", "boot1_drift", "boot63_drift")}
        par = []
        for _, _, _, r in sample_portfolios(cfg, R, elig, n, n_ports):     # units eligible at a random start date
            nu, sd = r.mean(), r.std(ddof=1)
            par.append((nu, sd))
            for T, H in Hs.items():
                for nm, m in (("gbm_drift", nu), ("gbm_zero", 0.0)):
                    acc[nm][T].append((float(gbm_fp(m, sd, sd, .5, H)), norm.cdf((np.log(.5) - m * H) / (sd * H ** .5))))
            for nm, L in (("boot1_drift", 1), ("boot63_drift", 63)):
                sn = _paths_prob(r, set(Hs.values()), L, n_paths, rng)
                for T, H in Hs.items():
                    acc[nm][T].append(sn[H])
        for T in Hs:
            e = emp.loc[(.5, T, n)]
            rows.append({"n": n, "T": T, "source": "data", "touch": e["p_ruin"], "end": e["p_terminal"]})
            x = emp_ex.loc[(.5, T, n)]
            rows.append({"n": n, "T": T, "source": "data_ex_2007_08", "touch": x["p_ruin"], "end": x["p_terminal"]})
            # every portfolio given the median drift and volatility: no dispersion of estimated drifts,
            # which otherwise fills the model's end-of-horizon tail with badly drifting units
            m, sdm = np.median(par, axis=0)
            rows.append({"n": n, "T": T, "source": "gbm_median_unit", "touch": float(gbm_fp(m, sdm, sdm, .5, Hs[T])),
                         "end": norm.cdf((np.log(.5) - m * Hs[T]) / (sdm * Hs[T] ** .5)), "nu_ann": m * 252, "sd_ann": sdm * 252 ** .5})
            for nm in acc:
                a = np.mean(acc[nm][T], axis=0)
                rows.append({"n": n, "T": T, "source": nm, "touch": a[0], "end": a[1]})
    d = pd.DataFrame(rows)
    d["multiple"] = d["touch"] / d["end"]
    d.to_csv(OUT / "touch_end_multiple.csv", index=False)
    print(d.pivot_table(index=["T", "n"], columns="source", values="multiple").round(1).to_string())


def per_start(cfg):
    """Realised per-start-date shares of the base run (cached; same seeds as `python -m ruin empirical`)."""
    from .. import empirical as E
    f = cfg.data.processed_dir / "empirical_per_start.parquet"
    if not f.exists():
        proc = cfg.data.processed_dir
        stock, port = E.run(cfg, pd.read_parquet(proc / "adj_close_wide.parquet"), pd.read_parquet(proc / "eligibility.parquet"))
        E.per_start_shares(stock, port, cfg.ruin.barrier_losses).to_parquet(f, index=False)
    return pd.read_parquet(f)


def postcrisis(n_ports=300, n_paths=2000):
    """In-sample zero-drift comparison repeated on the post-crisis sample alone: models fitted to returns from
    April 2009 against start dates from April 2009, next to the full sample. Unlike `regime`, neither side
    sees the 2008 crash."""
    from ..model_pipeline import log_returns, sample_portfolios
    from ..v4.forecast import gbm_fp, q_sigma
    from ..v4.inference import mbb_ci
    cfg = load_config()
    elig = pd.read_parquet(cfg.data.processed_dir / "eligibility.parquet")
    shares = per_start(cfg)
    shares = shares[shares["barrier_loss"] == .5]
    R = log_returns(cfg)
    Hs = {T: 252 * T for T in (1, 3, 5)}
    rows = []
    for lab, t0 in (("full", "2005-01-01"), ("from_2009_04", "2009-04-01")):
        el = elig[elig["eligible"] & (elig["start_date"] >= t0)]
        for n in (1, 3, 10):
            rng = get_rng(cfg.seed, "v11_post", lab, n)
            acc = {T: {m: [] for m in ("gbm0", "gbm0_q21", "boot63")} for T in Hs}
            # same population as the realised rate: n stocks eligible at a random start date
            for _, _, _, r in sample_portfolios(cfg, R.loc[t0:], el, n, n_ports):
                r = r - r.mean()
                sd, s21 = r.std(ddof=1), q_sigma(r, 21)
                sn = _paths_prob(r, set(Hs.values()), 63, n_paths, rng)
                for T, H in Hs.items():
                    acc[T]["gbm0"].append(float(gbm_fp(0., sd, sd, .5, H)))
                    acc[T]["gbm0_q21"].append(float(gbm_fp(0., s21, sd, .5, H)))
                    acc[T]["boot63"].append(sn[H][0])
            for T in Hs:
                g = shares[(shares["T"] == T) & (shares["n"] == n) & (shares["start_date"] >= t0)].sort_values("start_date")
                p = g["p"].to_numpy()
                lo, hi = mbb_ci(p, 12 * T, seed=cfg.seed)
                for m, v in acc[T].items():
                    rows.append({"sample": lab, "n": n, "T": T, "model": m, "p_model": np.mean(v), "p_emp": p.mean(),
                                 "p_lo": lo, "p_hi": hi, "ratio": np.mean(v) / p.mean(), "n_starts": len(p)})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "postcrisis.csv", index=False)
    print(d.pivot_table(index=["T", "n"], columns=["sample", "model"], values="ratio").round(2).to_string())


def forecast_single():
    """`forecast` for single stocks, closed forms only (the bootstraps are in the v4 test)."""
    from ..v4 import forecast as F
    F.bootstrap_hits = lambda hist, levels, *a, **k: np.full((len(levels), len(hist)), np.nan)
    forecast(sizes=(1,), methods=("GBM0", "GBM0_q21"), tag="_single")


def forecast(sizes=(3, 10), methods=("GBM0", "GBM0_q21", "BOOT1", "BOOT63"), tag=""):
    from ..v4 import forecast as F
    cfg = load_config()
    P = pd.read_parquet(cfg.data.processed_dir / "adj_close_wide.parquet")
    elig = pd.read_parquet(cfg.data.processed_dir / "eligibility.parquet")
    rows, per = [], []
    for W in (504, 756):
        u = F.run(cfg, P, elig, horizons=(1, 3), sizes=sizes, n_ports=200, n_paths=200, W=W, min_hist=int(W * 2 / 3))
        d0 = u["start_date"]
        spl = {"all": d0 == d0, "common": d0 >= "2008-08-01", "2007-08": d0 <= GFC[1], "2009+": d0 > GFC[1]}
        for lab, m in spl.items():
            rows.append(F.evaluate(u[m], [.5, .7, .9], methods=methods).assign(window=W, sample=lab, first=d0[m].min().date()))
        cols = ["hit_0.50"] + [f"{x}_0.50" for x in methods]
        per.append(u.groupby(["n", "T", "start_date"])[cols].mean().reset_index().assign(window=W))
    r = pd.concat(rows)
    r.to_csv(OUT / f"forecast_windows{tag}.csv", index=False)
    pd.concat(per).to_csv(OUT / f"forecast_windows_per_start{tag}.csv", index=False)
    print(r[r.barrier_loss == .5].pivot_table(index=["n", "T", "window", "sample"], columns="method", values="ratio").round(2).to_string())


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    for a in sys.argv[1:]:
        {"regime": regime, "delist": delist, "delist_rerun": delist_rerun, "multiple": multiple, "postcrisis": postcrisis, "forecast": forecast, "forecast_single": forecast_single}[a]()
