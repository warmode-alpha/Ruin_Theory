"""v10 numbers: \\V{key} macros and booktabs tables for paper/v10/framework.tex, read from
outputs/tables/v10/*.csv (and committed v5 CSVs for prior-evidence pointers). No hand-typed numbers.
Usage: python -m ruin.v10.numbers
"""
from __future__ import annotations

import pandas as pd

from ..config import PROJECT_ROOT
from .framework import OUT

GEN = PROJECT_ROOT / "paper" / "v10" / "generated"
V5 = PROJECT_ROOT / "outputs" / "tables" / "v5"
M: dict[str, str] = {}


def pc(x, d=1):
    return f"{100 * x:.{d}f}"


def put(k, v):
    M[k] = v


def macros():
    st = pd.read_csv(OUT / "v10_strategies.csv")
    for _, r in st.iterrows():
        b = f"st-{r['sample']}-{r.screen}-{r.strat}-T{r['T']}-n{r.n}"
        for m in ("r50", "r30", "geo", "p5", "med"):
            put(f"{b}-{m}", pc(r[m]))
        put(f"{b}-f", pc(r.f, 0))
        put(f"{b}-geose", pc(r.geo_se))
        put(f"{b}-r50se", pc(r.r50_se))
    cal = pd.read_csv(OUT / "v10_calibration.csv")
    for _, r in cal.iterrows():
        b = f"cal-{r.period}-T{r['T']}-n{r.n}"
        put(f"{b}-real", pc(r.real50))
        put(f"{b}-pred", pc(r.pred50_m))
        put(f"{b}-ratio", f"{r.ratio50_m:.2f}")
        put(f"{b}-ratiod", f"{r.ratio50_d:.2f}")
        put(f"{b}-ratio30", f"{r.ratio30_m:.2f}")
    au = pd.read_csv(OUT / "v10_auc.csv")
    for _, r in au.iterrows():
        put(f"auc-T{int(r['T'])}-n{int(r.n)}", f"{r.auc_within:.2f}")
    sc = pd.read_csv(OUT / "v10_screens.csv")
    for _, r in sc.iterrows():
        b = f"sc-T{r['T']}-n{r.n}-{r.screen}"
        for m in ("r50", "geo", "d_r50", "d_r50_se", "d_geo", "d_geo_se"):
            put(f"{b}-{m.replace('_', '')}", pc(r[m]))
    sg = pd.read_csv(OUT / "v10_sigmas.csv")
    for _, r in sg.iterrows():
        put(f"sig-{r.screen}-n{r.n}", pc(r["50%"], 0))
        put(f"sig-{r.screen}-n{r.n}-p90", pc(r["90%"], 0))
    from .framework import f_star
    for scr in ("all", "core_lv"):
        med = float(sg[(sg.screen == scr) & (sg.n == 10)]["50%"].iloc[0])
        put(f"bucket-{scr}-n10-T5", pc(1 - float(f_star(med, 5)), 0))
    st0 = st[st["sample"] == "full"]
    put("starts-T1", str(int(st0[(st0["T"] == 1)]["starts"].max())))
    put("starts-T5", str(int(st0[(st0["T"] == 5)]["starts"].max())))
    # prior evidence (v5, committed CSVs)
    h = pd.read_csv(V5 / "hedge_results.csv")
    h = h[(h["sample"] == "full") & (h["T"] == 5)].set_index(["n", "strategy"])
    put("v5-n10-base", pc(h.loc[(10, "base"), "p50"]))
    put("v5-n10-put", pc(h.loc[(10, "nifty_put"), "p50"]))
    put("v5-n10-put-dg", pc(-h.loc[(10, "nifty_put"), "d_g"]))
    put("v5-n1-put", pc(h.loc[(1, "nifty_put"), "p50"]))
    put("v5-n1-base", pc(h.loc[(1, "base"), "p50"]))
    put("v5-n1-ssput", pc(h.loc[(1, "ss_put"), "p50"]))
    put("v5-n1-stopclose", pc(h.loc[(1, "stop_tr30_close"), "p50"]))
    put("v5-n1-stop", pc(h.loc[(1, "stop_tr30"), "p50"]))
    put("v5-n10-voltgt-dg", pc(-h.loc[(10, "voltgt20"), "d_g"]))
    put("v5-n10-voltgt", pc(h.loc[(10, "voltgt20"), "p50"]))
    put("v5-n1-index", pc(h.loc[(1, "index_nifty50"), "p50"]))
    sv = pd.read_csv(V5 / "ruin_structure_surv.csv").set_index("measure")
    put("v5-t2t-halve", pc(sv.loc["T2T", "share_halve_after_entry"]))
    put("v5-t2t-ctrl", pc(sv.loc["T2T", "ctrl_share_halve_after"]))
    put("v5-asm-pre", pc(sv.loc["ASM", "median_ret_pre_252"], 0))
    sat = pd.read_csv(V5 / "ruin_structure_saturation.csv").set_index("T")
    for n in ("n1", "n10", "n20", "n30", "n50"):
        put(f"v5-sat-{n}", pc(sat.loc[5, n]))
    put("v5-sat-nifty", pc(sat.loc[5, "nifty"]))
    sr = pd.read_csv(V5 / "asm_rules.csv")
    sr = sr[(sr["T"] == 5) & (sr.n == 10)].set_index("variant")
    if "exit on T2T/GSM" in sr.index:
        put("v5-t2t-exit-dgeo", pc(sr.loc["exit on T2T/GSM", "d_geo"]))
        put("v5-t2t-exit-se", pc(sr.loc["exit on T2T/GSM", "d_geo_se"]))
    return st, cal, sc


def tab_calibration(cal):
    c = cal.set_index(["period", "T", "n"])
    L = [r"\begin{tabular}{r*{3}{rrr}rr}", r"\toprule",
         r" & \multicolumn{3}{c}{1 year} & \multicolumn{3}{c}{3 years} & \multicolumn{3}{c}{5 years} & \multicolumn{2}{c}{Ratio 5y by period}\\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
         r"$n$ & Real. & Pred. & Ratio & Real. & Pred. & Ratio & Real. & Pred. & Ratio & 2007--13 & 2014+\\", r"\midrule"]
    for n in (1, 5, 10, 20, 30):
        cells = []
        for T in (1, 3, 5):
            r = c.loc[("all", T, n)]
            cells += [pc(r.real50), pc(r.pred50_m), f"{r.ratio50_m:.2f}"]
        cells += [f"{c.loc[('2007-13', 5, n)].ratio50_m:.2f}", f"{c.loc[('2014+', 5, n)].ratio50_m:.2f}"]
        L.append(f"{n} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tab_reckoner():
    rk = pd.read_csv(OUT / "v10_reckoner.csv")
    Ts = (1, 3, 5, 10)
    L = [r"\begin{tabular}{r*{4}{r}@{\hskip 12pt}*{4}{r}}", r"\toprule",
         r" & \multicolumn{4}{c}{P(halve), fully invested, \%} & \multicolumn{4}{c}{Max.\ stock share $f^*$ ($\alpha$ = 5\%), \%}\\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"$\sigma_m$ & " + " & ".join(f"{T}y" for T in Ts) + " & " + " & ".join(f"{T}y" for T in Ts) + r"\\", r"\midrule"]
    for sig, g in rk.groupby("sigma"):
        g = g.set_index("T")
        L.append(f"{pc(sig, 0)}\\% & " + " & ".join(pc(g.loc[T, 'p50']) for T in Ts) + " & "
                 + " & ".join(pc(g.loc[T, 'f5'], 0) for T in Ts) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tab_sizing(st):
    s = st[(st["sample"] == "full") & (st.screen == "all")].set_index(["T", "n", "strat"])
    rows = (("hold", "Fully invested"), ("formula_a10", r"Formula, $\alpha$ = 10\%"), ("formula", r"Formula, $\alpha$ = 5\%"),
            ("formula_a01", r"Formula, $\alpha$ = 1\%"), ("bucket30", "Fixed 30\\% bucket"))
    L = [r"\begin{tabular}{ll*{3}{rrr}}", r"\toprule",
         r" & & \multicolumn{3}{c}{1 year} & \multicolumn{3}{c}{3 years} & \multicolumn{3}{c}{5 years}\\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
         r"$n$ & Rule & P(halve) & $\bar f$ & Geo & P(halve) & $\bar f$ & Geo & P(halve) & $\bar f$ & Geo\\", r"\midrule"]
    for n in (1, 10, 20):
        for k, (st_, nm) in enumerate(rows):
            cells = []
            for T in (1, 3, 5):
                r = s.loc[(T, n, st_)]
                cells += [pc(r.r50), pc(r.f, 0), pc(r.geo)]
            L.append((f"{n}" if k == 0 else "") + f" & {nm} & " + " & ".join(cells) + r"\\")
        if n != 20:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tab_screens():
    sc = pd.read_csv(OUT / "v10_screens.csv")
    sc = sc[sc["T"] == 5].set_index(["n", "screen"])
    rows = (("big250", "Market-cap rank $\\le$ 250 (Large + Mid)"), ("top100", "Market-cap rank $\\le$ 100"),
            ("lowvol", "Monthly vol $\\le$ cross-sectional median"), ("noknife", "Not $>$50\\% below 1-year high"),
            ("nosurv", "No NSE surveillance in past 12 months"), ("nopenny", "Not penny (close $<$ Rs 10) or SME"),
            ("combo", "Core screen: first, fourth, fifth, sixth"), ("combo_lv", "Core screen + low vol"))
    L = [r"\begin{tabular}{l*{2}{rrr}}", r"\toprule",
         r" & \multicolumn{3}{c}{1 stock} & \multicolumn{3}{c}{10 stocks}\\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Screen at purchase & P(halve) & $\Delta$ P(halve) & $\Delta$ Geo & P(halve) & $\Delta$ P(halve) & $\Delta$ Geo\\",
         r"\midrule"]
    a1, a10 = sc.loc[(1, "all")], sc.loc[(10, "all")]
    L.append(f"None (all eligible) & {pc(a1.r50)} & -- & -- & {pc(a10.r50)} & -- & --\\\\")
    for k, nm in rows:
        cells = []
        for n in (1, 10):
            r = sc.loc[(n, k)]
            cells += [pc(r.r50), f"{pc(r.d_r50)} ({pc(r.d_r50_se)})", f"{pc(r.d_geo)} ({pc(r.d_geo_se)})"]
        L.append(f"{nm} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def tab_framework(st):
    s = st.set_index(["sample", "screen", "strat", "T", "n"])
    rows = (("full", "all", "hold", "All eligible, fully invested"),
            ("full", "core_lv", "hold", "1. Screen (core + low vol)"),
            ("full", "core_lv", "formula", r"2. + formula bucket ($\alpha$ = 5\%)"),
            ("full", "core_lv", "formula_stop", "3. + stop rule with buy-back"),
            ("full", "all", "formula_stop", "Formula + stop, no screen"),
            ("2014+", "all", "hold", "All eligible, fully invested (2014+)"),
            ("2014+", "combo_lv", "formula_stop", "Full framework incl.\\ surveillance (2014+)"))
    L = [r"\begin{tabular}{l*{3}{rrrr}}", r"\toprule",
         r" & \multicolumn{4}{c}{1 stock} & \multicolumn{4}{c}{10 stocks} & \multicolumn{4}{c}{20 stocks}\\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}",
         r"Layer (5-year horizon) & P50 & P30 & Geo & p5 & P50 & P30 & Geo & p5 & P50 & P30 & Geo & p5\\", r"\midrule"]
    for k, (smp, scr, strat, nm) in enumerate(rows):
        if k == 5:
            L.append(r"\addlinespace")
        cells = []
        for n in (1, 10, 20):
            r = s.loc[(smp, scr, strat, 5, n)]
            cells += [pc(r.r50), pc(r.r30), pc(r.geo), pc(r.p5)]
        L.append(f"{nm} & " + " & ".join(cells) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    st, cal, sc = macros()
    for name, txt in (("tab_calibration", tab_calibration(cal)), ("tab_reckoner", tab_reckoner()),
                      ("tab_sizing", tab_sizing(st)), ("tab_screens", tab_screens()),
                      ("tab_framework", tab_framework(st))):
        (GEN / f"{name}.tex").write_text(txt + "\n")
    with open(GEN / "numbers.tex", "w") as fh:
        fh.write("% generated by python -m ruin.v10.numbers -- do not edit\n\\makeatletter\n")
        for k, v in M.items():
            fh.write(f"\\@namedef{{v@{k}}}{{{v}}}\n")
        fh.write("\\makeatother\n\\newcommand{\\V}[1]{\\ifcsname v@#1\\endcsname\\csname v@#1\\endcsname"
                 "\\else\\textbf{??#1}\\fi}\n")
    print(f"{len(M)} macros")


if __name__ == "__main__":
    main()
