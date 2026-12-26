"""v11 tables and number macros for the journal paper (paper/latex/main.tex). Nothing typed by hand.

Reads outputs/tables/v11/*.csv (from ruin.v11.gaps) and outputs/tables/*.csv; writes outputs/tables/paper/v11_*.tex
and v11_numbers.tex (\\V{key} macros). Run: python -m ruin.v11.tables
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, load_config
from ..tables import write
from ..v4.tables import P, R

TAB = PROJECT_ROOT / "outputs" / "tables"
V11 = TAB / "v11"
M: dict[str, str] = {}


def rng(s, f=R, d=2):
    return f"{f(np.min(s), d)}--{f(np.max(s), d)}"


def tab_postcrisis(cfg):
    d = pd.read_csv(V11 / "postcrisis.csv")
    lab = {"gbm0": "GBM", "gbm0_q21": "GBM-m", "boot63": "Boot 63"}
    rows = {}
    for (T, n), g in d.groupby(["T", "n"]):
        r = {}
        for s, sl in (("full", "all"), ("from_2009_04", "post")):
            x = g[g["sample"] == s].set_index("model")
            r[f"Real., {sl}"] = P(x["p_emp"].iloc[0])
            if s != "full":                                  # full-sample intervals are in the headline table
                r["95% CI, post"] = f"{P(x['p_lo'].iloc[0])}--{P(x['p_hi'].iloc[0])}"
            for m, ml in lab.items():
                r[f"{ml}, {sl}"] = R(x.loc[m, "ratio"])
                M[f"pc_{s}_{m}_{T}_{n}"] = R(x.loc[m, "ratio"])
            M[f"pc_{s}_emp_{T}_{n}"] = P(x["p_emp"].iloc[0])
        rows[(f"{T}y", n)] = r
    df = pd.DataFrame(rows).T
    df.index.names = ["Horizon", "n"]
    for s in ("full", "from_2009_04"):
        for m in lab:
            for T in (1, 3, 5):
                x = d[(d["sample"] == s) & (d["model"] == m) & (d["T"] == T) & (d["n"] > 1)]["ratio"]
                M[f"pc_{s}_{m}_{T}_port"] = rng(x)
            M[f"pc_{s}_{m}_single"] = rng(d[(d["sample"] == s) & (d["model"] == m) & (d["n"] == 1)]["ratio"])
    return write(df, cfg, "v11_tab_postcrisis", "Zero-drift models against realised halving, with and without the 2008 crisis.",
                 "tab:postcrisis",
                 "Real.: realised probability of a 50\\% loss (\\%). Columns GBM, GBM-m and Boot 63: model-implied divided by realised probability of a 50\\% loss (1 = unbiased). "
                 "All: returns and start dates from 2005--2006. Post: models fitted only to returns from April 2009 and compared "
                 "with start dates from April 2009, so neither side contains the crash. 300 random units per cell, equal-weight, "
                 "at least 756 common days. GBM: closed form, daily volatility. GBM-m: closed form, volatility from overlapping "
                 "21-day returns. Boot 63: stationary bootstrap of demeaned returns, mean block 63 days. CI: moving-block bootstrap.")


def tab_starts(cfg):
    d = pd.read_csv(V11 / "regime_split.csv")
    d = d[(d["barrier_loss"] == .5) & d["T"].isin([1, 3, 5]) & d["n"].isin([3, 5, 10])]
    lab = {"gbm_drift": "GBM drift", "gbm0": "GBM", "garch0": "GARCH", "ar5garch0": "AR5-GARCH", "gbm0_q21": "GBM-m", "boot63_0": "Boot 63"}
    rows = {}
    for (T, n), g in d.groupby(["T", "n"]):
        g = g.set_index("model")
        r = {"Realised (%)": f"{P(g['p_emp'].iloc[0])} / {P(g['p_emp_ex'].iloc[0])}"}
        for m, l in lab.items():
            r[l] = f"{R(g.loc[m, 'ratio'])} / {R(g.loc[m, 'ratio_ex'])}"
        rows[(f"{T}y", n)] = r
    df = pd.DataFrame(rows).T
    df.index.names = ["Horizon", "n"]
    for m in lab:
        for T in (1, 3, 5):
            x = d[(d["model"] == m) & (d["T"] == T)]
            M[f"st_{m}_{T}"], M[f"st_{m}_{T}_ex"] = rng(x["ratio"]), rng(x["ratio_ex"])
    return write(df, cfg, "v11_tab_starts", "Portfolio model ratios with all start dates and without 2007--2008 starts.",
                 "tab:starts",
                 "Each cell: all start dates / start dates in 2007--2008 removed. Model-implied divided by realised probability of a "
                 "50\\% loss. Models are fitted once, to full histories that include 2008, so only the realised rate changes. All "
                 "models have zero drift except GBM drift, whose drift is matched to the sample. AR5-GARCH: AR(5) mean with "
                 "GARCH(1,1) errors. Other models as in Table~\\ref{tab:postcrisis}.")


def tab_multiple(cfg):
    d = pd.read_csv(V11 / "touch_end_multiple.csv")
    lab = {"data": "Data", "data_ex_2007_08": "Data, ex 07-08", "gbm_zero": "GBM zero", "gbm_drift": "GBM drift",
           "gbm_median_unit": "GBM median", "boot63_drift": "Boot 63"}
    rows = {}
    for (T, n), g in d.groupby(["T", "n"]):
        g = g.set_index("source")
        r = {"Touch (%)": P(g.loc["data", "touch"]), "End (%)": P(g.loc["data", "end"], 2)}
        for s, l in lab.items():
            r[l] = R(g.loc[s, "multiple"], 1)
            M[f"mu_{s}_{T}_{n}"] = R(g.loc[s, "multiple"], 1 if g.loc[s, "multiple"] < 10 else 0)
        M[f"mu_touch_{T}_{n}"], M[f"mu_end_{T}_{n}"] = P(g.loc["data", "touch"]), P(g.loc["data", "end"], 1)
        rows[(f"{T}y", n)] = r
    df = pd.DataFrame(rows).T
    df.index.names = ["Horizon", "n"]
    mod = d[d["source"].isin(["gbm_zero", "gbm_drift", "gbm_median_unit", "boot63_drift", "boot1_drift"])]
    for n in (1, 3, 5, 10):
        for T in (1, 3, 5):
            M[f"mu_mod_{T}_{n}"] = rng(mod[(mod["n"] == n) & (mod["T"] == T)]["multiple"], R, 1)
    return write(df, cfg, "v11_tab_multiple", "How many times more often wealth touches a 50\\% loss than ends below it.",
                 "tab:multiple",
                 "Touch, End: realised probabilities of a 50\\% loss at some close within the horizon and at its end, all start dates. "
                 "Remaining columns: touch divided by end. Models: 300 random units per size fitted to full histories; model "
                 "probabilities are averaged over units before dividing. GBM drift and Boot 63 (stationary bootstrap, mean block 63 "
                 "days) keep each unit's sample drift. GBM zero has zero drift. GBM median gives every unit the median drift and volatility, which "
                 "removes the dispersion of estimated drifts.")


def tab_forecast(cfg):
    d = pd.concat([pd.read_csv(V11 / "forecast_windows_single.csv"), pd.read_csv(V11 / "forecast_windows.csv")])
    d = d[d["barrier_loss"] == .5]
    ms = {"GBM0": "GBM", "GBM0_q21": "GBM-m", "BOOT63": "Boot 63"}
    sl = {"all": "All starts", "common": "From Aug 2008", "2009+": "From 2009"}
    rows = {}
    for (n, T), g in d.groupby(["n", "T"]):
        for s, l in sl.items():
            r = {}
            for W, wl in ((504, "2y"), (756, "3y")):
                x = g[(g["sample"] == s) & (g["window"] == W)].set_index("method")
                r[f"Realised {wl} (%)"] = P(x["p_realised"].iloc[0])
                for m, ml in ms.items():
                    v = x["ratio"].get(m, np.nan)
                    r[f"{ml} {wl}"] = R(v)
                    M[f"fc_{m}_{W}_{s}_{T}_{n}"] = R(v)
                M[f"fc_real_{W}_{s}_{T}_{n}"] = P(x["p_realised"].iloc[0])
                M[f"fc_tc_{W}_{s}_{T}_{n}"] = R(x.loc["GBM0_q21", "timing_corr"])
            rows[(n, f"{T}y", l)] = r
    df = pd.DataFrame(rows).T
    df.index.names = ["n", "Horizon", "Start dates"]
    tc = d[(d["n"] > 1) & d["method"].isin(ms) & (d["sample"] != "2007-08")]["timing_corr"]
    M["tc_port_min"], M["tc_port_max"] = f"${tc.min():.2f}$", f"${tc.max():.2f}$"
    first = d[d["sample"] == "all"].groupby("window")["first"].min()
    return write(df, cfg, "v11_tab_forecast", "Out-of-sample forecasts of a 50\\% loss: one design, two trailing windows, three sets of start dates.",
                 "tab:fcwin",
                 "Ratio columns: mean forecast divided by realised probability, start dates weighted equally (1 = calibrated on average). "
                 "2y, 3y: length of the trailing window of daily returns, the only data a forecast uses. All forecasters have zero drift. "
                 f"All starts begin in {pd.Timestamp(first[504]):%B %Y} for the two-year window and {pd.Timestamp(first[756]):%B %Y} for the "
                 "three-year window. 200 random equal-weight buy-and-hold portfolios per start date (n = 3, 10); every eligible stock (n = 1, closed forms only). "
                 "Models as in Table~\\ref{tab:postcrisis}.")


def tab_delist(cfg):
    s = pd.read_csv(V11 / "delisting_summary.csv")
    lab = {"ret_first": "First BSE close", "ret_21": "1 month", "ret_63": "3 months", "ret_126": "6 months", "ret_252": "1 year"}
    rows = {}
    for smp, sl in (("ever_eligible", "Eligible firms"), ("all", "All firms")):
        x = s[s["sample"] == smp].set_index("measure")
        for m, l in lab.items():
            r = x.loc[m]
            rows[(sl, l)] = {"Firms": f"{int(r['n'])}", "Mean (%)": P(r["mean"]), "95% CI": f"{P(r['lo'])} to {P(r['hi'])}",
                             "Median (%)": P(r["median"]), "25th pct. (%)": P(r["p25"]), "Below -30% (%)": P(r["share_below_-30"], 0)}
            M[f"dl_{smp}_{m}_mean"], M[f"dl_{smp}_{m}_median"] = P(r["mean"]), P(r["median"])
            M[f"dl_{smp}_{m}_ci"], M[f"dl_{smp}_{m}_below"] = f"{P(r['lo'])} to {P(r['hi'])}", P(r["share_below_-30"], 0)
        M[f"dl_{smp}_nexit"], M[f"dl_{smp}_nbse"] = str(int(x["n_exits"].iloc[0])), str(int(x["n_bse"].iloc[0]))
    df = pd.DataFrame(rows).T
    df.index.names = ["Sample", "After last NSE trade"]
    r = pd.read_csv(V11 / "delisting_rerun.csv").pivot_table(index=["barrier_loss", "T", "n"], columns="variant", values="p_ruin")
    M["dl_max_bse30"] = P((r["bse_30"] - r["base"]).abs().max(), 1)
    M["dl_max_bse100"] = P((r["bse_100"] - r["base"]).abs().max(), 1)
    for v in ("base", "bse_30", "bse_100"):
        M[f"dl_{v}_90_10"] = P(r.loc[(.9, 10, 1), v])
    return write(df, cfg, "v11_tab_delist", "Returns on BSE after a stock's last NSE trade, exits other than mergers and voluntary delistings.",
                 "tab:delist",
                 f"Of {M['dl_all_nexit']} such exits, {M['dl_all_nbse']} continue to trade on BSE ({M['dl_ever_eligible_nbse']} of "
                 f"{M['dl_ever_eligible_nexit']} among firms that were ever eligible). Return: BSE total-return index after the given number of BSE "
                 "trading days divided by its value at the last NSE trade. Firms leave the table when BSE trading stops, so later rows "
                 "are conditional on trading. CI: bootstrap over firms.")


def main():
    cfg = load_config()
    for f in (tab_postcrisis, tab_starts, tab_multiple, tab_forecast, tab_delist):
        print(f(cfg))
    lines = ["% generated by ruin.v11.tables; do not edit", r"\newcommand{\V}[1]{\ifcsname V@#1\endcsname\csname V@#1\endcsname\else\PEND{#1}\fi}"]
    M.update({k: "$-$" + v[1:].replace("to -", "to $-$") for k, v in M.items() if v.startswith("-") and v != "--"})
    lines += [rf"\expandafter\def\csname V@{k}\endcsname{{{v}}}" for k, v in sorted(M.items())]
    (TAB / "paper" / "v11_numbers.tex").write_text("\n".join(lines) + "\n")
    print(len(M), "macros")


if __name__ == "__main__":
    main()
