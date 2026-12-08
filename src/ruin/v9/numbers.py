"""v9: India vs other markets, journal paper + two-page summary.  Every number in the LaTeX comes from here.

Reads only committed outputs in outputs/tables/v9 (no data download needed), written by src/ruin/v9/run_all.sh:
  the v6/v7 statistics rerun on data downloaded 2026-12-08, plus robust_*.csv from ruin.v9.robust.
  xmarket_summary.csv     ruin by portfolio size, correlations, crash timing, stop, regime (Panel A)
  outputs/tables/v6/xmarket_floor.csv       EW-market drift/vol/corr, Shapley split, 30-stock floor variants (Panel A)
  outputs/tables/v6/hyp_quickstats.csv      variance ratios, drawdown persistence (Panel A)
  outputs/tables/v6/hyp_sequence_tests.csv  block-reshuffle halving rates (Panel A)
  outputs/tables/v7/hyp_stock_stats.csv     like-for-like Yahoo survivors: India, Brazil, China, Indonesia (Panel B)
  outputs/tables/v7/hyp_dist_stats.csv      index level, local currency and USD (Panel C)

Writes paper/v9/generated/: numbers.tex (\\V{key} macros), tab_*.tex, and paper/v9/experimental_log.md.
Usage: PYTHONPATH=src python -m ruin.v9.numbers
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
V9 = ROOT / "outputs/tables/v9"          # fresh rerun of every v6/v7 statistic (src/ruin/v9/run_all.sh)
V6 = V7 = V9
GEN = ROOT / "paper/v9/generated"
LOG = ROOT / "paper/v9/experimental_log.md"

A_ORDER = ["india", "india_survivors", "brazil", "korea", "taiwan", "indonesia", "south_africa", "us"]
A_FOREIGN = A_ORDER[2:]
LBL = {"india": "India", "india_survivors": "India, survivors only", "brazil": "Brazil", "korea": "Korea",
       "taiwan": "Taiwan", "indonesia": "Indonesia", "south_africa": "South Africa", "us": "United States",
       "in_yahoo": "India (Yahoo)", "china": "China"}
B_ORDER = ["in_yahoo", "brazil", "china", "indonesia"]
INDEX = {"india": "Nifty 50 TR", "india_survivors": "Nifty 50 TR", "brazil": "Ibovespa (TR)", "korea": "KOSPI (price)",
         "taiwan": "TAIEX (price)", "indonesia": "JCI (price)", "south_africa": "JSE Top 40 (price)",
         "us": "S\\&P 500 TR"}

M: dict[str, str] = {}
LOGROWS: list[str] = []


def pc(x, d=1):
    return "--" if pd.isna(x) else f"{100 * x:.{d}f}"


def f2(x):
    return "--" if pd.isna(x) else f"{x:.2f}"


def put(k, v, note=""):
    M[k] = v
    LOGROWS.append(f"| `{k}` | {v} | {note} |")


def rng_txt(s, fmt=pc):
    return f"{fmt(s.min())}--{fmt(s.max())}"


def load():
    S = pd.read_csv(V6 / "xmarket_summary.csv").set_index("market")
    F = pd.read_csv(V6 / "xmarket_floor.csv").set_index("market")
    Q = pd.read_csv(V6 / "hyp_quickstats.csv").set_index("market")
    T = pd.read_csv(V6 / "hyp_sequence_tests.csv").set_index("market")
    Y = pd.read_csv(V7 / "hyp_stock_stats.csv").set_index("market")
    D = pd.read_csv(V7 / "hyp_dist_stats.csv")
    # 1-year downside deviation of the EW market = daily semi-deviation (annualised) x sqrt(downside VR 1y)
    Y["all_dd1y"] = Y["all_semidev"] * np.sqrt(Y["all_dvr1y"])
    Y["top100_dd1y"] = Y["top100_semidev"] * np.sqrt(Y["top100_dvr1y"])
    Y["beyond_q"] = Y["all_halve5_actual"] - Y["all_halve5_block3m"]
    return S, F, Q, T, Y, D


def macros(S, F, Q, T, Y, D):
    i, fr = S.loc["india"], S.loc[A_FOREIGN]
    # ---- Panel A: ruin by size
    for n in (1, 3, 5, 10, 20, 30):
        put(f"in-n{n}", pc(i[f"p50_5y_n{n}"]), "India Prowess, P(halve within 5y), n stocks, %")
        put(f"sv-n{n}", pc(S.loc["india_survivors", f"p50_5y_n{n}"]), "India survivors only")
        put(f"fr-n{n}", rng_txt(fr[f"p50_5y_n{n}"]), "six foreign markets, min--max")
    for m in A_ORDER:
        put(f"{m}-n30", pc(S.loc[m, "p50_5y_n30"]))
        put(f"{m}-n1", pc(S.loc[m, "p50_5y_n1"]))
        put(f"{m}-n10", pc(S.loc[m, "p50_5y_n10"]))
    rank1 = int((fr["p50_5y_n1"] > i["p50_5y_n1"]).sum()) + 1
    put("in-n1-rank", {1: "highest", 2: "second highest"}.get(rank1, f"rank {rank1}"), "rank of India n=1 among 7")
    red = lambda s: 1 - s["p50_5y_n30"] / s["p50_5y_n1"]  # noqa: E731
    put("in-cut", pc(red(i), 0), "share of 1-stock ruin removed by 30 stocks, India")
    put("fr-cut", f"{pc(min(red(S.loc[m]) for m in A_FOREIGN), 0)}--{pc(max(red(S.loc[m]) for m in A_FOREIGN), 0)}")
    put("in-idx", pc(i.p50_5y_index), "index 5y halving"); put("fr-idx", rng_txt(fr.p50_5y_index))
    put("in-ew", pc(i.p50_5y_ew_all), "EW buy-and-hold all eligible"); put("fr-ew", rng_txt(fr.p50_5y_ew_all))
    for k in ("p50_1y_n1", "p50_1y_n10", "p50_1y_index"):
        put(f"in-{k}", pc(i[k])); put(f"fr-{k}", rng_txt(fr[k]))
    put("in-idxcagr", pc(i.idx_cagr_5y)); put("fr-idxcagr", rng_txt(fr.idx_cagr_5y))
    put("in-starts", str(int(i.starts))); put("in-stocks", f"{i.stocks_per_start:.0f}")
    put("sv-stocks", f"{S.loc['india_survivors', 'stocks_per_start']:.0f}")
    # effective number of non-overlapping 5y windows
    span = [(pd.Timestamp(S.loc[m, "last_start"]) - pd.Timestamp(S.loc[m, "first_start"])).days / 365.25 + 5
            for m in A_ORDER]
    put("eff-windows", f"{min(span) / 5:.1f}--{max(span) / 5:.1f}", "(last-first start + 5y)/5y")
    # ---- levels vs persistence
    f, q = F.loc["india"], Q.loc["india"]
    ff, qf = F.loc[A_FOREIGN[:-0] if False else [m for m in A_FOREIGN]], Q.loc[A_FOREIGN]
    for k, fmt in (("drift_ann", pc), ("port_vol_ann", pc), ("stock_vol_ann", pc), ("implied_corr", f2)):
        put(f"in-{k}", fmt(f[k])); put(f"fr-{k}", rng_txt(ff[k], fmt))
    for k in ("corr_calm", "corr_crash"):
        put(f"in-{k}", f2(i[k])); put(f"fr-{k}", rng_txt(fr[k], f2))
    for k, fmt in (("vr1m", f2), ("vr3m", f2), ("vr1y", f2), ("ac_quarter", f2), ("ew_maxdd", lambda x: pc(x, 0)),
                   ("frac_below30", lambda x: pc(x, 0)), ("lag_share_beta", f2)):
        put(f"in-{k}", fmt(q[k])); put(f"fr-{k}", rng_txt(qf[k], fmt))
    put("in-longest", f"{q.longest_below30_days:.0f}")
    put("fr-longest", f"{qf.longest_below30_days.min():.0f}--{qf.longest_below30_days.max():.0f}")
    put("fr-vr1y-noindo", rng_txt(qf.drop("indonesia").vr1y, f2))
    # ---- sequence / reshuffle / Shapley
    t, tf = T.loc["india"], T.loc[A_FOREIGN]
    put("in-pact", pc(f.p_actual), "EW market (monthly rebalanced) 5y halving"); put("fr-pact", rng_txt(ff.p_actual))
    put("in-piid", pc(f.p_iid), "daily returns reshuffled"); put("fr-piid", rng_txt(ff.p_iid))
    for L in (1, 5, 21, 63, 252, 504):
        put(f"in-L{L}", pc(t[f"L{L}"])); put(f"fr-L{L}", rng_txt(tf[f"L{L}"]))
    put("phi-shape", f"{pc(ff.phi_shape.min(), 0)} to {pc(ff.phi_shape.max(), 0)}", "Shapley pp, sequence")
    other = ff[["phi_drift", "phi_stock_vol", "phi_corr"]]
    put("phi-other", f"{pc(other.min().min(), 0)} to {pc(other.max().max(), 0)}", "Shapley pp, each of drift/vol/corr")
    phi3 = other.sum(axis=1)
    put("phi-three", f"{pc(phi3.min(), 0)} to {pc(phi3.max(), 0)}", "sum of the three")
    for k in ("floor30_all", "floor30_top100", "floor30_lowvol", "floor30_exgfc"):
        put(f"in-{k}", pc(f[k])); put(f"fr-{k}", rng_txt(ff[k]))
    put("in-runup", pc(t.floor_after_top_quartile_runup)); put("in-norunup", pc(t.floor_other))
    # ---- crash timing, stop, regime
    put("in-n10crash", pc(i.share_n10_hits_top10pct_quarters, 0)); put("fr-n10crash", rng_txt(fr.share_n10_hits_top10pct_quarters, lambda x: pc(x, 0)))
    put("in-n1idx", pc(i.share_n1_hits_idx_down20, 0)); put("fr-n1idx", rng_txt(fr.share_n1_hits_idx_down20, lambda x: pc(x, 0)))
    put("in-bh10", pc(i.bh10_p50)); put("in-stop10", pc(i.stop10_p50))
    put("fr-stop10", rng_txt(fr.stop10_p50)); put("fr-bh10", rng_txt(fr.bh10_p50))
    put("in-stopgeo", f"{100 * i.stop_minus_bh_geo:+.1f}"); put("in-stopgeo-se", f"{100 * i.stop_minus_bh_geo_se:.1f}")
    put("sv-stopgeo", f"{100 * S.loc['india_survivors', 'stop_minus_bh_geo']:+.1f}")
    put("fr-stopgeo", f"{100 * fr.stop_minus_bh_geo.min():+.1f} to {100 * fr.stop_minus_bh_geo.max():+.1f}")
    put("in-diff1", f"{100 * i.diff_n1:+.1f}"); put("in-diff1-se", f"{100 * i.diff_n1_se:.1f}")
    put("sv-diff1", f"{100 * S.loc['india_survivors', 'diff_n1']:+.1f}")
    put("in-diff10", f"{100 * i.diff_n10:+.1f}"); put("in-diff10-se", f"{100 * i.diff_n10_se:.1f}")
    # ---- survivorship gap (India Prowess - survivors)
    for n in (1, 10, 30):
        put(f"gap-n{n}", f"{100 * (i[f'p50_5y_n{n}'] - S.loc['india_survivors', f'p50_5y_n{n}']):.1f}")
    # ---- Panel B (Yahoo, 4 markets)
    yi, yf = Y.loc["in_yahoo"], Y.loc[["brazil", "china", "indonesia"]]
    for k in ("stock_sd", "stock_mad", "stock_semidev", "all_sd", "all_semidev", "all_dd1y", "all_halve5_actual",
              "all_halve5_block3m", "all_halve5_daily_shuffle", "floor30_all", "floor30_top100", "beyond_q",
              "all_frac_below30", "limit_hit_share", "zero_ret_share", "stock_p_halve_1y", "rest_halve5_actual",
              "top100_halve5_actual"):
        put(f"yb-in-{k}", pc(yi[k])); put(f"yb-fr-{k}", rng_txt(yf[k].dropna()))
        for m in B_ORDER:
            put(f"yb-{m}-{k}", pc(Y.loc[m, k]))
    for k in ("all_vr1m", "all_vr3m", "all_vr1y", "all_dvr1y", "lag_share_beta_rest", "top100_vr1y", "rest_vr1y"):
        put(f"yb-in-{k}", f2(yi[k])); put(f"yb-fr-{k}", rng_txt(yf[k], f2))
        for m in B_ORDER:
            put(f"yb-{m}-{k}", f2(Y.loc[m, k]))
    put("yb-in-longest", f"{yi.all_longest_below30:.0f}")
    put("yb-cn-stocks", f"{Y.loc['china', 'stocks_per_start']:.0f}")
    # ---- Panel C (index level, local vs USD)
    for _, r in D.iterrows():
        key = r.series.lower().replace(" ", "")[:14] + "-" + r.currency
        for k in ("p_halve_5y", "sd", "maxdd", "cagr"):
            put(f"ix-{key}-{k}", pc(r[k]))
        put(f"ix-{key}-vr1y", f2(r.vr1y))


def macros_wdi():
    w = pd.read_csv(ROOT / "data/external/worldbank/wdi_4mkts_2005_2024.csv")
    n = w[w.indicator.str.contains("npl")]
    ind = n[n.iso3 == "IND"].set_index("year").value
    put("wdi-in-npl-peak", f"{ind.max():.1f}", "India bank NPL % of loans, WDI peak")
    put("wdi-in-npl-peakyr", str(int(ind.idxmax())))
    above = ind[ind > 5].index
    put("wdi-in-npl-above5", f"{above.min()}--{above.max()}", "years with NPL > 5%")
    peers = n[n.iso3 != "IND"].groupby("iso3").value.max()
    put("wdi-fr-npl-peak", f"{peers.min():.1f}--{peers.max():.1f}", "peer peaks BRA/CHN/IDN")


def table_sample(S, Y):
    rows = []
    for m in A_ORDER:
        r = S.loc[m]
        src = "CMIE Prowess" if m == "india" else ("Prowess, firms listed in 2026" if m == "india_survivors" else "Yahoo Finance")
        surv = "No" if m == "india" else "Yes"
        rows.append(f"{LBL[m]} & {src} & {INDEX[m]} & {r.first_start[:7]} to {r.last_start[:7]} & {int(r.starts)} & "
                    f"{r.stocks_per_start:.0f} & {surv} \\\\")
    body = "\n".join(rows)
    rowsb = []
    for m in B_ORDER:
        r = Y.loc[m]
        src = {"in_yahoo": "Yahoo, NSE listings today", "china": "Yahoo, random 2,000 of SSE/SZSE"}.get(m, "Yahoo Finance")
        rowsb.append(f"{LBL[m]} & {src} & from {r.first_start[:7]} & {r.stocks_per_start:.0f} & Yes \\\\")
    return ("\\begin{tabular}{lllllrr}\n\\toprule\nMarket & Price source & Index & Start months & Starts & "
            "Eligible stocks & Survivors only \\\\\n\\midrule\n\\multicolumn{7}{l}{\\emph{Panel A: ruin panel (seven markets)}}\\\\\n"
            + body + "\n\\midrule\n\\multicolumn{7}{l}{\\emph{Panel B: like-for-like Yahoo sample (four markets)}}\\\\\n"
            + "\n".join(f"{x.split(' & ')[0]} & {x.split(' & ')[1]} & -- & {x.split(' & ')[2]} & -- & "
                        f"{x.split(' & ')[3]} & Yes \\\\" for x in rowsb)
            + "\n\\bottomrule\n\\end{tabular}\n")


def table_ruin(S):
    cols = ["p50_5y_n1", "p50_5y_n3", "p50_5y_n5", "p50_5y_n10", "p50_5y_n20", "p50_5y_n30", "p50_5y_index",
            "p50_5y_ew_all", "p50_1y_n1", "p50_1y_n10", "p50_1y_index"]
    out = []
    for m in A_ORDER:
        r = S.loc[m]
        cells = " & ".join(pc(r[c]) for c in cols)
        name = f"\\textbf{{{LBL[m]}}}" if m == "india" else LBL[m]
        out.append(f"{name} & {cells} \\\\")
        if m == "india_survivors":
            out.append("\\midrule")
    return ("\\begin{tabular}{l*{8}{r}@{\\hspace{14pt}}*{3}{r}}\n\\toprule\n"
            " & \\multicolumn{8}{c}{Five years} & \\multicolumn{3}{c}{One year}\\\\\n"
            "\\cmidrule(lr){2-9}\\cmidrule(lr){10-12}\n"
            "Market & $n{=}1$ & 3 & 5 & 10 & 20 & 30 & Index & EW all & $n{=}1$ & 10 & Index \\\\\n\\midrule\n"
            + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n")


def table_levels(S, F, Q):
    spec = [  # label, frame, col, fmt
        ("\\emph{Levels}", None, None, None),
        ("Average single-stock volatility, \\% p.a.", F, "stock_vol_ann", lambda x: pc(x, 0)),
        ("Equal-weight market volatility, \\% p.a.", F, "port_vol_ann", lambda x: pc(x, 0)),
        ("Equal-weight market drift, \\% p.a.", F, "drift_ann", lambda x: pc(x, 0)),
        ("Implied average correlation", F, "implied_corr", f2),
        ("Average correlation, calm quarters", S, "corr_calm", f2),
        ("Average correlation, index $\\geq$20\\% down", S, "corr_crash", f2),
        ("\\emph{Persistence}", None, None, None),
        ("Variance ratio, 1 month", Q, "vr1m", f2),
        ("Variance ratio, 3 months", Q, "vr3m", f2),
        ("Variance ratio, 1 year", Q, "vr1y", f2),
        ("Autocorrelation of quarterly returns", Q, "ac_quarter", f2),
        ("Delayed-beta share", Q, "lag_share_beta", f2),
        ("Maximum drawdown, \\%", Q, "ew_maxdd", lambda x: pc(x, 0)),
        ("Time $>$30\\% below peak, \\%", Q, "frac_below30", lambda x: pc(x, 0)),
        ("Longest spell $>$30\\% below peak, days", Q, "longest_below30_days", lambda x: f"{x:.0f}"),
    ]
    ms = ["india"] + A_FOREIGN
    head = " & ".join(["India"] + [LBL[m].replace("United States", "US").replace("South Africa", "S.\\,Africa") for m in A_FOREIGN])
    out = []
    for lab, fr, c, fmt in spec:
        if fr is None:
            out.append(f"\\multicolumn{{8}}{{l}}{{{lab}}}\\\\")
            continue
        vals = [fmt(fr.loc[m, c]) for m in ms]
        vals[0] = f"\\textbf{{{vals[0]}}}"
        out.append(f"{lab} & " + " & ".join(vals) + " \\\\")
    return ("\\begin{tabular}{l*{7}{r}}\n\\toprule\n & " + head + " \\\\\n\\midrule\n" + "\n".join(out)
            + "\n\\bottomrule\n\\end{tabular}\n")


def table_like(Y):
    spec = [
        ("\\emph{Day-to-day dispersion}", None, None),
        ("Typical stock: SD, \\% p.a.", "stock_sd", pc),
        ("Typical stock: MAD, \\% p.a.", "stock_mad", pc),
        ("Typical stock: semi-deviation, \\% p.a.", "stock_semidev", pc),
        ("EW market: SD, \\% p.a.", "all_sd", pc),
        ("EW market: semi-deviation, \\% p.a.", "all_semidev", pc),
        ("\\emph{Build-up over months and years (EW market)}", None, None),
        ("Variance ratio, 1 month", "all_vr1m", f2),
        ("Variance ratio, 3 months", "all_vr3m", f2),
        ("Variance ratio, 1 year", "all_vr1y", f2),
        ("Downside variance ratio, 1 year", "all_dvr1y", f2),
        ("Downside deviation at 1 year, \\% p.a.", "all_dd1y", pc),
        ("Time $>$30\\% below peak, \\%", "all_frac_below30", lambda x: pc(x, 0)),
        ("\\emph{Ruin (P halve within 5 years, \\%)}", None, None),
        ("EW market, actual order", "all_halve5_actual", pc),
        ("EW market, 3-month blocks reshuffled", "all_halve5_block3m", pc),
        ("EW market, days reshuffled", "all_halve5_daily_shuffle", pc),
        ("Actual minus 3-month blocks, pp", "beyond_q", lambda x: f"{100 * x:+.1f}"),
        ("30 stocks, all eligible", "floor30_all", pc),
        ("30 stocks, 100 most traded", "floor30_top100", pc),
        ("\\emph{Trading frictions}", None, None),
        ("Delayed-beta share, below top 100", "lag_share_beta_rest", f2),
        ("Stock-days at a price limit, \\%", "limit_hit_share", pc),
        ("Stock-days with zero return, \\%", "zero_ret_share", pc),
    ]
    out = []
    for lab, c, fmt in spec:
        if c is None:
            out.append(f"\\multicolumn{{5}}{{l}}{{{lab}}}\\\\")
            continue
        vals = [fmt(Y.loc[m, c]) if not pd.isna(Y.loc[m, c]) else "--" for m in B_ORDER]
        vals[0] = f"\\textbf{{{vals[0]}}}"
        out.append(f"{lab} & " + " & ".join(vals) + " \\\\")
    return ("\\begin{tabular}{lrrrr}\n\\toprule\n & India & Brazil & China & Indonesia \\\\\n\\midrule\n"
            + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n")


def table_floor(F, T):
    ms = ["india"] + A_FOREIGN
    head = " & ".join(["India"] + [LBL[m].replace("United States", "US").replace("South Africa", "S.\\,Africa") for m in A_FOREIGN])
    spec = [
        ("\\emph{30-stock floor, P(halve 5y), \\%}", None, None, None),
        ("All eligible stocks", F, "floor30_all", pc),
        ("100 most traded stocks", F, "floor30_top100", pc),
        ("Less volatile half", F, "floor30_lowvol", pc),
        ("Start months outside 2007--09", F, "floor30_exgfc", pc),
        ("\\emph{EW market, P(halve 5y), \\%}", None, None, None),
        ("Actual return order", F, "p_actual", pc),
        ("Daily returns reshuffled", F, "p_iid", pc),
        ("Reshuffled in 1-month blocks", T, "L21", pc),
        ("Reshuffled in 3-month blocks", T, "L63", pc),
        ("Reshuffled in 1-year blocks", T, "L252", pc),
        ("\\emph{Shapley split of gap to India, pp}", None, None, None),
        ("Drift", F, "phi_drift", lambda x: f"{100 * x:+.1f}"),
        ("Single-stock volatility", F, "phi_stock_vol", lambda x: f"{100 * x:+.1f}"),
        ("Correlation", F, "phi_corr", lambda x: f"{100 * x:+.1f}"),
        ("Sequence of returns", F, "phi_shape", lambda x: f"{100 * x:+.1f}"),
    ]
    out = []
    for lab, fr, c, fmt in spec:
        if fr is None:
            out.append(f"\\multicolumn{{8}}{{l}}{{{lab}}}\\\\")
            continue
        vals = [fmt(fr.loc[m, c]) for m in ms]
        if c.startswith("phi"):
            vals[0] = "--"
        vals[0] = f"\\textbf{{{vals[0]}}}"
        out.append(f"{lab} & " + " & ".join(vals) + " \\\\")
    return ("\\begin{tabular}{l*{7}{r}}\n\\toprule\n & " + head + " \\\\\n\\midrule\n" + "\n".join(out)
            + "\n\\bottomrule\n\\end{tabular}\n")


def table_timing(S):
    ms = ["india", "india_survivors"] + A_FOREIGN
    head = " & ".join(LBL[m].replace("United States", "US").replace("South Africa", "S.\\,Africa")
                      .replace("India, survivors only", "India surv.") for m in ms)
    pp = lambda x: f"{100 * x:+.1f}"  # noqa: E731
    spec = [
        ("\\emph{When ruin happens}", None, None),
        ("1 stock: halvings with index $\\geq$20\\% down, \\%", "share_n1_hits_idx_down20", lambda x: pc(x, 0)),
        ("10 stocks: halvings in worst 10\\% of quarters, \\%", "share_n10_hits_top10pct_quarters", lambda x: pc(x, 0)),
        ("\\emph{20\\% trailing stop to the index, 10 stocks}", None, None),
        ("P(halve 5y), buy and hold, \\%", "bh10_p50", pc),
        ("P(halve 5y), with stop, \\%", "stop10_p50", pc),
        ("Geometric return, stop minus hold, pp", "stop_minus_bh_geo", pp),
        ("\\quad (Newey--West SE)", "stop_minus_bh_geo_se", lambda x: f"({100 * x:.1f})"),
        ("\\emph{Starts 2015+ minus before 2015, P(halve 5y)}", None, None),
        ("1 stock, pp", "diff_n1", pp),
        ("\\quad (Newey--West SE)", "diff_n1_se", lambda x: f"({100 * x:.1f})"),
        ("10 stocks, pp", "diff_n10", pp),
        ("\\quad (Newey--West SE)", "diff_n10_se", lambda x: f"({100 * x:.1f})"),
    ]
    out = []
    for lab, c, fmt in spec:
        if c is None:
            out.append(f"\\multicolumn{{9}}{{l}}{{{lab}}}\\\\")
            continue
        vals = [fmt(S.loc[m, c]) for m in ms]
        vals[0] = f"\\textbf{{{vals[0]}}}"
        out.append(f"{lab} & " + " & ".join(vals) + " \\\\")
    return ("\\begin{tabular}{l*{8}{r}}\n\\toprule\n & " + head + " \\\\\n\\midrule\n" + "\n".join(out)
            + "\n\\bottomrule\n\\end{tabular}\n")


def table_index(D):
    out = []
    names = D.series.unique()
    for s in names:
        a = D[(D.series == s) & (D.currency == "local")].iloc[0]
        b = D[(D.series == s) & (D.currency == "usd")].iloc[0]
        out.append(f"{s} & {pc(a.cagr)} & {pc(b.cagr)} & {pc(a.sd)} & {pc(b.sd)} & {pc(a.maxdd, 0)} & {pc(b.maxdd, 0)}"
                   f" & {f2(a.vr1y)} & {f2(b.vr1y)} & {pc(a.p_halve_5y)} & {pc(b.p_halve_5y)} \\\\")
    return ("\\begin{tabular}{l*{10}{r}}\n\\toprule\n & \\multicolumn{2}{c}{CAGR, \\%} & \\multicolumn{2}{c}{SD, \\% p.a.}"
            " & \\multicolumn{2}{c}{Max DD, \\%} & \\multicolumn{2}{c}{VR 1 year} & \\multicolumn{2}{c}{P(halve 5y), \\%}\\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\n"
            "Index & Local & USD & Local & USD & Local & USD & Local & USD & Local & USD \\\\\n\\midrule\n"
            + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n")


# ---------------------------------------------------------------------------
# robustness layer (ruin.v9.robust)
# ---------------------------------------------------------------------------
def ci_txt(r, d=1):
    return f"{pc(r.est, d)} [{pc(r.lo, d)}, {pc(r.hi, d)}]"


def robust(S):
    C = pd.read_csv(V9 / "robust_ci.csv")
    Dd = pd.read_csv(V9 / "robust_diff.csv")
    U = pd.read_csv(V9 / "robust_surv.csv")
    Us = pd.read_csv(V9 / "robust_usd.csv").set_index("market")
    R = pd.read_csv(V9 / "robust_vr.csv").set_index("market")
    c = C.set_index(["market", "stat"])
    for m in A_ORDER:
        for st in ("n1", "n10", "n30", "index", "ew_all", "usd_n30"):
            if (m, st) in c.index:
                r = c.loc[(m, st)]
                put(f"ci-{m}-{st}", f"{pc(r.lo)}--{pc(r.hi)}", "95% circular block bootstrap, block 60 months")
    us_ = pd.read_csv(V9 / "universe_sizes.csv").set_index("market").listed
    put("univ-us", f"{us_['us']:,}"); put("univ-cn", f"{us_['china']:,}")
    put("ci-block", str(60)); put("ci-reps", "2,000")
    fr = C[C.market.isin(A_FOREIGN) & (C.stat == "n30")]
    put("ci-fr-n30-hi", pc(fr.hi.max()), "highest upper bound among foreign 30-stock floors")
    for base, tag in (("india", "in"), ("india_survivors", "sv")):
        for st in ("n1", "n10", "n30"):
            d = Dd[(Dd.base == base) & (Dd.stat == st)]
            put(f"dd-{tag}-{st}", f"{pc(d['diff'].min())}--{pc(d['diff'].max())}", "India minus foreign, pp, range")
            put(f"dd-{tag}-{st}-minlo", pc(d.lo.min()), "lowest 95% lower bound of the difference")
            put(f"dd-{tag}-{st}-npos", str(int((d.lo > 0).sum())), "markets where the 95% CI excludes 0")
            put(f"dd-{tag}-{st}-pmax", f"{d.p_le0.max():.3f}", "max bootstrap share <= 0")
            put(f"dd-{tag}-{st}-np05", str(int((d.p_le0 < 0.05).sum())), "markets with one-sided bootstrap p < 0.05")
            put(f"dd-{tag}-{st}-p05not", ", ".join(LBL[x] for x in d.loc[d.p_le0 >= 0.05, "foreign"]) or "none")
    put("dd-common-min", str(int(Dd.common_starts.min())))
    for n in (1, 10, 30):
        u = U[U.n == n]
        put(f"g-n{n}", f"{u.g.iloc[0]:.2f}", "India full/survivor ratio")
        put(f"kstar-n{n}", f"{u.k_breakeven.min():.1f}", "smallest break-even multiple of India's bias")
        put(f"kstar-n{n}-mkt", LBL[u.loc[u.k_breakeven.idxmin(), "market"]])
        for k in (1, 2, 3):
            put(f"adj-k{k}-n{n}", rng_txt(u[f"adj_k{k}"]), f"adjusted foreign range, k={k}")
    for m in A_ORDER:
        for st in ("usd_n1", "usd_n10", "usd_n30", "usd_index", "usd_ew_all"):
            put(f"usd-{m}-{st}", pc(Us.loc[m, st]))
    fu = Us.loc[A_FOREIGN]
    for st in ("usd_n1", "usd_n10", "usd_n30", "usd_index"):
        put(f"usd-fr-{st}", rng_txt(fu[st]))
    put("usd-in-fx", pc(-Us.loc["india", "fx_change_5y_median"]), "median 5y loss of USD value of 1 INR")
    for m in R.index:
        for h in ("1m", "3m", "1y"):
            put(f"vrz-{m}-{h}", f"{R.loc[m, 'z_' + h]:.1f}"); put(f"vro-{m}-{h}", f2(R.loc[m, "vr_" + h]))
    rf = R.loc[[m for m in A_FOREIGN if m in R.index]]
    for h in ("1m", "3m", "1y"):
        put(f"vrz-fr-{h}", f"{rf['z_' + h].min():.1f}--{rf['z_' + h].max():.1f}")
    return C, Dd, U, Us, R


def table_ci(C):
    c = C.set_index(["market", "stat"])
    out = []
    for m in A_ORDER:
        cells = [ci_txt(c.loc[(m, st)]) for st in ("n1", "n10", "n30", "index", "ew_all")]
        name = f"\\textbf{{{LBL[m]}}}" if m == "india" else LBL[m]
        out.append(f"{name} & " + " & ".join(cells) + " \\\\")
        if m == "india_survivors":
            out.append("\\midrule")
    return ("\\begin{tabular}{lccccc}\n\\toprule\nMarket & $n{=}1$ & $n{=}10$ & $n{=}30$ & Index & EW all \\\\\n\\midrule\n"
            + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n")


def table_diff(Dd):
    out = []
    for f in A_FOREIGN:
        cells = []
        for base in ("india", "india_survivors"):
            for st in ("n10", "n30"):
                r = Dd[(Dd.base == base) & (Dd.foreign == f) & (Dd.stat == st)].iloc[0]
                cells.append(f"{100 * r['diff']:+.1f} [{100 * r.lo:+.1f}, {100 * r.hi:+.1f}]")
        out.append(f"{LBL[f]} & " + " & ".join(cells) + " \\\\")
    return ("\\begin{tabular}{lcccc}\n\\toprule\n & \\multicolumn{2}{c}{India (all firms) minus market}"
            " & \\multicolumn{2}{c}{India survivors minus market}\\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n"
            "Market & $n{=}10$ & $n{=}30$ & $n{=}10$ & $n{=}30$ \\\\\n\\midrule\n" + "\n".join(out)
            + "\n\\bottomrule\n\\end{tabular}\n")


def table_surv(U):
    out = []
    for f in A_FOREIGN:
        r10 = U[(U.n == 10) & (U.market == f)].iloc[0]
        r30 = U[(U.n == 30) & (U.market == f)].iloc[0]
        out.append(f"{LBL[f]} & {pc(r30.p_surv)} & {pc(r30.adj_k1)} & {pc(r30.adj_k2)} & {pc(r30.adj_k3)} & "
                   f"{r30.k_breakeven:.1f} & {r10.k_breakeven:.1f} \\\\")
    i30 = U[U.n == 30].iloc[0]
    return ("\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{4}{c}{30 stocks, P(halve 5y), \\%} & "
            "\\multicolumn{2}{c}{Break-even $k^*$}\\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\n"
            "Market & Survivors & $k{=}1$ & $k{=}2$ & $k{=}3$ & $n{=}30$ & $n{=}10$ \\\\\n\\midrule\n"
            + "\n".join(out) + f"\n\\midrule\nIndia (all firms) & \\multicolumn{{6}}{{l}}{{{pc(i30.india_full)} "
            f"(survivors {pc(i30.india_surv)}; ratio $g$ = {i30.g:.2f})}}\\\\\n\\bottomrule\n\\end{{tabular}}\n")


def table_usd(S, Us):
    out = []
    for m in A_ORDER:
        r = S.loc[m]
        u = Us.loc[m]
        name = f"\\textbf{{{LBL[m]}}}" if m == "india" else LBL[m]
        out.append(f"{name} & {pc(r.p50_5y_n1)} & {pc(u.usd_n1)} & {pc(r.p50_5y_n10)} & {pc(u.usd_n10)} & "
                   f"{pc(r.p50_5y_n30)} & {pc(u.usd_n30)} & {pc(r.p50_5y_index)} & {pc(u.usd_index)} & "
                   f"{100 * u.fx_change_5y_median:+.0f} \\\\")
        if m == "india_survivors":
            out.append("\\midrule")
    return ("\\begin{tabular}{l*{8}{r}r}\n\\toprule\n & \\multicolumn{2}{c}{$n{=}1$} & \\multicolumn{2}{c}{$n{=}10$}"
            " & \\multicolumn{2}{c}{$n{=}30$} & \\multicolumn{2}{c}{Index} & FX, 5y\\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
            "Market & Local & USD & Local & USD & Local & USD & Local & USD & median \\% \\\\\n\\midrule\n"
            + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n")


def table_vr(R):
    ms = [m for m in ["india"] + A_FOREIGN + ["in_yahoo", "china"] if m in R.index]
    out = []
    for m in ms:
        lab = {"in_yahoo": "India (Yahoo survivors)"}.get(m, LBL[m])
        if m == "in_yahoo":
            out.append("\\midrule")
        cells = " & ".join(f"{R.loc[m, 'vr_' + h]:.2f} ({R.loc[m, 'z_' + h]:.1f})" for h in ("1m", "3m", "1y"))
        out.append(f"{lab} & {cells} \\\\")
    return ("\\begin{tabular}{lccc}\n\\toprule\nEqual-weight market & 1 month & 3 months & 1 year \\\\\n\\midrule\n"
            + "\n".join(out) + "\n\\bottomrule\n\\end{tabular}\n")


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    S, F, Q, T, Y, D = load()
    macros(S, F, Q, T, Y, D)
    macros_wdi()
    C, Dd, U, Us, R = robust(S)
    with open(GEN / "numbers.tex", "w") as fh:
        fh.write("% generated by python -m ruin.v9.numbers -- do not edit\n\\makeatletter\n")
        for k, v in M.items():
            fh.write(f"\\@namedef{{v@{k}}}{{{v}}}\n")
        fh.write("\\makeatother\n\\newcommand{\\V}[1]{\\ifcsname v@#1\\endcsname\\csname v@#1\\endcsname"
                 "\\else\\textbf{??#1}\\fi}\n")
    for name, fn in (("tab_sample", lambda: table_sample(S, Y)), ("tab_ruin", lambda: table_ruin(S)),
                     ("tab_levels", lambda: table_levels(S, F, Q)), ("tab_like", lambda: table_like(Y)),
                     ("tab_floor", lambda: table_floor(F, T)), ("tab_timing", lambda: table_timing(S)),
                     ("tab_index", lambda: table_index(D)), ("tab_ci", lambda: table_ci(C)),
                     ("tab_diff", lambda: table_diff(Dd)), ("tab_surv", lambda: table_surv(U)),
                     ("tab_usd", lambda: table_usd(S, Us)), ("tab_vr", lambda: table_vr(R))):
        (GEN / f"{name}.tex").write_text(fn())
    LOG.write_text(
        "# Experimental log, v9 cross-market paper (generated by `python -m ruin.v9.numbers`; do not edit)\n\n"
        "Source of truth for every number in `paper/v9/*.tex`. Inputs: `outputs/tables/v9/*.csv` "
        "(fresh v6/v7 statistics + robust_*.csv). Ranges are min--max over the six foreign markets (Panel A) or over Brazil, "
        "China, Indonesia (Panel B, prefix `yb-`). Percentages unless stated.\n\n| key | value | note |\n|---|---|---|\n"
        + "\n".join(LOGROWS) + "\n")
    print(f"{len(M)} macros, 7 tables -> {GEN}")


if __name__ == "__main__":
    main()
