"""v10 summaries: formula calibration, sizing rule, screens, combined framework -> outputs/tables/v10/*.csv.

Standard errors are Newey-West over the monthly start series (lag = 12 x horizon in years), because
portfolios formed in the same or adjacent months share most of their path.
Usage: python -m ruin.v10.analyze
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..empirical import newey_west_se
from .framework import OUT, p_ruin

SPLIT = pd.Timestamp("2014-01-01")


def load():
    d = pd.read_parquet(OUT / "units.parquet")
    for L in (30, 50):
        d[f"pm{L}"] = p_ruin(d["sig_m"], d["T"], L / 100)
        d[f"pd{L}"] = p_ruin(d["sig_d"], d["T"], L / 100)
    d["period"] = np.where(d["start"] < SPLIT, "2007-13", "2014+")
    return d


def _nw(series, T):
    s = series.dropna().to_numpy()
    return float(newey_west_se(s, lag=12 * T)) if len(s) > 12 * T + 2 else np.nan


def stats(x: pd.DataFrame, T: int) -> dict:
    """Pooled metrics; SE of ruin rate and geometric return from the per-start means."""
    ps = x.groupby("start").agg(r50=("r50", "mean"), r30=("r30", "mean"), lw=("logW", "mean"))
    return dict(r50=x["r50"].mean(), r50_se=_nw(ps["r50"], T), r30=x["r30"].mean(),
                geo=np.expm1(x["logW"].mean() / T), geo_se=_nw(ps["lw"], T) / T,
                med=np.expm1(x["logW"].median() / T), p5=np.expm1(x["logW"].quantile(0.05) / T),
                f=x["f"].mean(), starts=ps.shape[0], units=len(x))


def calibration(d):
    h = d[(d.screen == "all") & (d.strat == "hold")]
    rows = []
    for (T, n, per), x in list(h.groupby(["T", "n", "period"])) + [((T, n, "all"), x) for (T, n), x in h.groupby(["T", "n"])]:
        ps = x.groupby("start")[["r50", "pm50", "pd50", "r30", "pm30"]].mean()
        rows.append(dict(T=T, n=n, period=per, real50=x.r50.mean(), pred50_m=x.pm50.mean(), pred50_d=x.pd50.mean(),
                         real30=x.r30.mean(), pred30_m=x.pm30.mean(),
                         ratio50_m=x.r50.mean() / x.pm50.mean(), ratio50_d=x.r50.mean() / x.pd50.mean(),
                         ratio30_m=x.r30.mean() / x.pm30.mean(),
                         gap50_se=_nw(ps.r50 - ps.pm50, T), starts=len(ps)))
    return pd.DataFrame(rows)


def deciles(d):
    """Pooled across n: realised vs predicted by decile of the predicted probability (50% loss)."""
    h = d[(d.screen == "all") & (d.strat == "hold")].copy()
    out = []
    for T, x in h.groupby("T"):
        q = pd.qcut(x["pm50"].rank(method="first"), 10, labels=False)
        g = x.groupby(q).agg(pred=("pm50", "mean"), real=("r50", "mean"), units=("r50", "size"))
        g["T"], g["decile"] = T, g.index + 1
        out.append(g)
    return pd.concat(out, ignore_index=True)


def auc(d):
    from scipy.stats import mannwhitneyu
    h = d[(d.screen == "all") & (d.strat == "hold")]
    rows = []
    for (T, n), x in h.groupby(["T", "n"]):
        # within-start ranking (demeaned by start), then pooled AUC
        z = x["pm50"] - x.groupby("start")["pm50"].transform("mean")
        y = x["r50"].to_numpy()
        if y.all() or (~y).all():
            continue
        u = mannwhitneyu(z[y], z[~y]).statistic
        rows.append(dict(T=T, n=n, auc_within=u / (y.sum() * (~y).sum())))
    return pd.DataFrame(rows)


def strategies(d):
    rows = []
    s = d[d.screen.isin(["all", "combo", "combo_lv", "core_lv"]) & d.n.isin([1, 10, 20]) & (d.strat != "hold") | (d.strat == "hold") & d.screen.isin(["all", "combo", "combo_lv", "core_lv"]) & d.n.isin([1, 10, 20])]
    for (T, n, scr, st), x in s.groupby(["T", "n", "screen", "strat"]):
        for per, m in (("full", x.start >= "2007-01-01"), ("2014+", x.start >= SPLIT)):
            if scr in ("combo", "combo_lv") and per == "full":
                continue
            if m.sum() == 0:
                continue
            rows.append(dict(T=T, n=n, screen=scr, strat=st, sample=per, **stats(x[m], T)))
    return pd.DataFrame(rows)


def screens(d):
    """Each screen alone vs all eligible, from 2014 (surveillance data), buy-and-hold."""
    rows = []
    s = d[(d.strat == "hold") & (d.start >= SPLIT) & d.n.isin([1, 10])]
    for (T, n, scr), x in s.groupby(["T", "n", "screen"]):
        rows.append(dict(T=T, n=n, screen=scr, **stats(x, T)))
    r = pd.DataFrame(rows)
    base = r[r.screen == "all"].set_index(["T", "n"])
    r["d_r50"] = r["r50"] - r.set_index(["T", "n"]).index.map(base["r50"])
    r["d_geo"] = r["geo"] - r.set_index(["T", "n"]).index.map(base["geo"])
    # paired SE: per-start difference vs all
    ses = []
    for _, row in r.iterrows():
        a = s[(s["T"] == row["T"]) & (s.n == row.n) & (s.screen == row.screen)].groupby("start")[["r50", "logW"]].mean()
        b = s[(s["T"] == row["T"]) & (s.n == row.n) & (s.screen == "all")].groupby("start")[["r50", "logW"]].mean()
        j = a.join(b.add_suffix("_b"), how="inner")
        ses.append((_nw(j.r50 - j.r50_b, row["T"]), _nw(j.logW - j.logW_b, row["T"]) / row["T"]))
    r["d_r50_se"], r["d_geo_se"] = zip(*ses)
    return r


def sigmas(d):
    """Typical trailing monthly volatility by screen and size (the formula's input), all starts."""
    h = d[(d.strat == "hold") & (d["T"] == 1)]
    return h.groupby(["screen", "n"])["sig_m"].describe(percentiles=[0.1, 0.5, 0.9]).reset_index()


def reckoner():
    """Ready reckoner: f* (alpha 5%, L 50%) and P(halve) at full investment, by sigma and horizon."""
    from .framework import f_star
    rows = []
    for sig in (0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60):
        for T in (1, 3, 5, 10):
            rows.append(dict(sigma=sig, T=T, p50=float(p_ruin(sig, T, 0.5)), f5=float(f_star(sig, T)),
                             f1=float(f_star(sig, T, alpha=0.01))))
    return pd.DataFrame(rows)


def main():
    d = load()
    for name, fn in (("calibration", calibration), ("deciles", deciles), ("auc", auc),
                     ("strategies", strategies), ("screens", screens),
                     ("sigmas", sigmas)):
        t = fn(d)
        t.to_csv(OUT / f"v10_{name}.csv", index=False, float_format="%.5f")
        print(f"== {name}\n{t.round(3).to_string()}\n")
    reckoner().to_csv(OUT / "v10_reckoner.csv", index=False, float_format="%.5f")


if __name__ == "__main__":
    main()
