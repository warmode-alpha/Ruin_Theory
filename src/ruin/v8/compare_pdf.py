"""v8: two-page PDF 'India vs six markets: variability and risk of ruin' (observational, no hypotheses).

Every number in the text is read from the v6 CSVs (no hand-typed numbers). Run compare_figures first.
Usage: python -m ruin.v8.compare_pdf  -> outputs/v8_compare/india_vs_markets_summary.pdf
"""
from __future__ import annotations

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

from .compare_figures import FOREIGN, LABEL, OUT, load

W = A4[0] - 24 * mm
ST = {
    "t": ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=13.5, leading=16, spaceAfter=2),
    "sub": ParagraphStyle("sub", fontName="Helvetica", fontSize=8, leading=10, textColor=colors.HexColor("#666666"),
                          spaceAfter=4),
    "h": ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=9.5, leading=12, spaceBefore=4, spaceAfter=2),
    "b": ParagraphStyle("b", fontName="Helvetica", fontSize=8, leading=10.2, leftIndent=8, bulletIndent=0,
                        spaceAfter=1.5),
    "p": ParagraphStyle("p", fontName="Helvetica", fontSize=8, leading=10.2, spaceAfter=2),
    "cap": ParagraphStyle("cap", fontName="Helvetica-Oblique", fontSize=7, leading=8.6,
                          textColor=colors.HexColor("#444444"), spaceAfter=3),
    "n": ParagraphStyle("n", fontName="Helvetica", fontSize=6.8, leading=8.4, textColor=colors.HexColor("#333333")),
}


def pc(x, d=1):
    return f"{100 * x:.{d}f}%"


def rng(t, col, sc=100, d=1, unit="%"):
    v = t.loc[[m for m in FOREIGN if m in t.index], col] * sc
    return f"{v.min():.{d}f}–{v.max():.{d}f}{unit}"


def rank(t, col):
    v = t.loc[["india"] + [m for m in FOREIGN if m in t.index], col].rank(ascending=False)
    return int(v["india"]), len(v)


def ordinal(k):
    return {1: "highest", 2: "second highest", 3: "third highest"}.get(k, f"{k}th highest")


def img(name, width):
    from PIL import Image as PI
    w, h = PI.open(OUT / f"{name}.png").size
    return Image(str(OUT / f"{name}.png"), width=width, height=width * h / w)


def build():
    s, f, q, t = load()
    i, j = s.loc["india"], s.loc["india_survivors"]
    cut = lambda m: 1 - s.loc[m, "p50_5y_n30"] / s.loc[m, "p50_5y_n1"]  # noqa: E731
    cuts = pd.Series({m: cut(m) for m in FOREIGN})

    obs_ruin = [
        f"<b>Single stock.</b> A randomly chosen Indian stock halved within five years in {pc(i.p50_5y_n1)} of cases "
        f"({pc(j.p50_5y_n1)} on survivors only), against {rng(s, 'p50_5y_n1')} in the six markets; India is "
        f"{ordinal(rank(s, 'p50_5y_n1')[0])} of seven (Indonesia {pc(s.loc['indonesia', 'p50_5y_n1'])}).",
        f"<b>Portfolios.</b> The gap widens as stocks are added. Ten stocks: India {pc(i.p50_5y_n10)} vs "
        f"{rng(s, 'p50_5y_n10')}. Thirty stocks: India {pc(i.p50_5y_n30)} vs {rng(s, 'p50_5y_n30')}. Going from 1 to 30 "
        f"stocks removes {pc(cut('india'), 0)} of single-stock ruin in India and {100 * cuts.min():.0f}–"
        f"{pc(cuts.max(), 0)} elsewhere.",
        f"<b>Market level.</b> The broad index halved in {pc(i.p50_5y_index)} of five-year windows in India "
        f"({rng(s, 'p50_5y_index')} elsewhere), but the equal-weight portfolio of all eligible stocks halved in "
        f"{pc(i.p50_5y_ew_all)} ({rng(s, 'p50_5y_ew_all')} elsewhere).",
        f"<b>One year.</b> Single stock: India {pc(i.p50_1y_n1)} vs {rng(s, 'p50_1y_n1')}; ten stocks: "
        f"{pc(i.p50_1y_n10)} vs {rng(s, 'p50_1y_n10')}. Over one year India sits at the top of the range rather than "
        f"outside it.",
        f"<b>Timing.</b> {pc(i.share_n10_hits_idx_down20, 0)} of Indian ten-stock halvings occurred while the index was "
        f"at least 20% below its peak ({rng(s, 'share_n10_hits_idx_down20', d=0)} elsewhere); India's three worst "
        f"quarters were {i.top_quarters_n10}.",
    ]
    fi, qi, ti = f.loc["india"], q.loc["india"], t.loc["india"]
    obs_var = [
        f"<b>Levels are typical.</b> Average single-stock volatility {pc(fi.stock_vol_ann, 0)} "
        f"({rng(f, 'stock_vol_ann', d=0)}), equal-weight market volatility {pc(fi.port_vol_ann, 0)} "
        f"({rng(f, 'port_vol_ann', d=0)}), drift {pc(fi.drift_ann, 0)} ({rng(f, 'drift_ann', d=0)}), implied "
        f"correlation {fi.implied_corr:.2f} ({rng(f, 'implied_corr', 1, 2, '')}). Correlation rises in crash quarters "
        f"everywhere: India {i.corr_calm:.2f} to {i.corr_crash:.2f}.",
        f"<b>Persistence is not.</b> Variance ratio over one month {qi.vr1m:.2f} ({rng(q, 'vr1m', 1, 2, '')}) and "
        f"three months {qi.vr3m:.2f} ({rng(q, 'vr3m', 1, 2, '')}), both the highest. At one year {qi.vr1y:.2f}; only "
        f"Indonesia is higher ({q.loc['indonesia', 'vr1y']:.2f}).",
        f"<b>Drawdowns are deeper and longer.</b> Equal-weight market maximum drawdown {pc(qi.ew_maxdd, 0)} "
        f"({rng(q, 'ew_maxdd', d=0)}); time spent more than 30% below peak {pc(qi.frac_below30, 0)} "
        f"({rng(q, 'frac_below30', d=0)}); longest such spell {qi.longest_below30_days:.0f} trading days "
        f"({rng(q, 'longest_below30_days', 1, 0, '')}).",
        f"<b>Order of returns.</b> With daily returns reshuffled, India's equal-weight market halves in "
        f"{pc(ti.L1)} of windows ({rng(t, 'L1')}), against {pc(ti.actual)} actual. Keeping 3-month blocks gives "
        f"{pc(ti.L63)} ({rng(t, 'L63')}).",
        f"<b>Universe.</b> Among each market's 100 most traded stocks the 30-stock rate is {pc(fi.floor30_top100)} for "
        f"India ({rng(f, 'floor30_top100')}); excluding 2007–09 starts it is {pc(fi.floor30_exgfc)} "
        f"({rng(f, 'floor30_exgfc')}).",
    ]

    # table
    cols = [("p50_5y_n1", s, "1 stock"), ("p50_5y_n10", s, "10"), ("p50_5y_n30", s, "30"),
            ("p50_5y_ew_all", s, "EW all"), ("p50_5y_index", s, "Index"), ("p50_1y_n1", s, "1 stock, 1y"),
            ("stock_vol_ann", f, "Stock vol"), ("vr1m", q, "VR 1m"), ("frac_below30", q, "DD>30% time")]
    head = ["Market"] + [c for *_, c in cols]
    rows = [head]
    for m in ["india", "india_survivors"] + FOREIGN:
        r = [LABEL[m].replace("India (survivors only)", "India, survivors")]
        for k, tb, _ in cols:
            if m not in tb.index:
                r.append("–")
            elif k == "vr1m":
                r.append(f"{tb.loc[m, k]:.2f}")
            else:
                r.append(f"{100 * tb.loc[m, k]:.1f}")
        rows.append(r)
    tab = Table(rows, colWidths=[28 * mm] + [(W - 28 * mm) / len(cols)] * len(cols))
    tab.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Helvetica", 7.2), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 7.2),
        ("FONT", (0, 1), (-1, 1), "Helvetica-Bold", 7.2), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black), ("LINEBELOW", (0, 2), (-1, 2), 0.4, colors.grey),
        ("LINEBELOW", (0, -1), (-1, -1), 0.6, colors.black), ("BACKGROUND", (0, 1), (-1, 2), colors.HexColor("#fdeee6")),
        ("TOPPADDING", (0, 0), (-1, -1), 1.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.2)]))

    doc = SimpleDocTemplate(str(OUT / "india_vs_markets_summary.pdf"), pagesize=A4, leftMargin=12 * mm,
                            rightMargin=12 * mm, topMargin=10 * mm, bottomMargin=9 * mm,
                            title="India vs six equity markets: variability and risk of ruin")
    el = [Paragraph("India vs six equity markets: return variability and risk of ruin", ST["t"]),
          Paragraph("Observational summary for risk modellers of undiversified portfolios. Same engine for every market: "
                    f"monthly starts {s.first_start.min()[:7]} to {s.last_start.max()[:7]}, equal-weight buy-and-hold "
                    "portfolios of n random liquid stocks, ruin = wealth touches 50% of start (first passage). "
                    "Local-currency total returns. Differences are reported, not explained.", ST["sub"]),
          Paragraph("Risk of ruin", ST["h"])]
    el += [Paragraph(b, ST["b"], bulletText="•") for b in obs_ruin]
    el += [Spacer(0, 2), img("fig1_ruin_by_size", W),
           Paragraph("Figure 1. Probability that an equal-weight buy-and-hold portfolio of n random eligible stocks "
                     "falls to half its starting value within 5 years (a) and 1 year (b), averaged over monthly start "
                     "dates. India survivors only = the same Prowess data restricted to firms still listed, the "
                     "like-for-like comparison with the Yahoo-based markets.", ST["cap"]),
           Paragraph("Table 1. India and each market on the headline statistics", ST["h"]), tab,
           Paragraph("Five-year P(halve) in %, except 1 stock 1y (one-year), Stock vol (average annualised single-stock "
                     "volatility, %), VR 1m (variance ratio of monthly to daily returns of the equal-weight market) and "
                     "DD&gt;30% time (share of days the equal-weight market is more than 30% below its peak). "
                     "Data: india_vs_market_table.csv.", ST["cap"]),
           PageBreak(),
           Paragraph("Return variability", ST["h"])]
    el += [Paragraph(b, ST["b"], bulletText="•") for b in obs_var]
    el += [Spacer(0, 2), img("fig2_variability", 0.9 * W),
           Paragraph("Figure 2. Each row on its own scale; India marked and labelled. Volatility, drift and correlation "
                     "are for daily returns of the equal-weight market of eligible stocks; calm vs crash = calendar "
                     "quarters with the index less / at least 20% below its 1-year high. Variance ratio = variance of "
                     "k-period returns over k times the daily variance (1 = random walk; above 1 = moves continue, below "
                     "1 = moves reverse).", ST["cap"]),
           Table([[img("fig3_sequence", W / 2 - 12 * mm), img("fig4_floor", W / 2 - 12 * mm)]],
                 colWidths=[W / 2, W / 2], style=[("VALIGN", (0, 0), (-1, -1), "TOP")]),
           Paragraph("Figure 3. (a) Five-year halving rate of the equal-weight market when its daily returns are "
                     "reshuffled in blocks of the given length (order kept inside each block), and the actual rate. "
                     "(b) Thirty-stock five-year halving rate drawn from all eligible stocks, the 100 most traded, the "
                     "less volatile half, or excluding 2007–09 starts. Colours as in Figures 1–2; India = diamond.",
                     ST["cap"]),
           Paragraph("Data and caveats", ST["h"]),
           Paragraph("India: CMIE Prowess, survivorship-free, delisted firms kept at their exit value. Other markets: "
                     "Yahoo Finance, firms listed today only (US: random 2,000 NYSE/Nasdaq listings). Survivorship lowers "
                     f"India's 5-year rates by {100 * (i.p50_5y_n1 - j.p50_5y_n1):.1f} pp (1 stock), "
                     f"{100 * (i.p50_5y_n10 - j.p50_5y_n10):.1f} pp (10) and {100 * (i.p50_5y_n30 - j.p50_5y_n30):.1f} pp "
                     "(30), so foreign figures are likely understated by a similar order. Eligibility: traded on ≥126 "
                     "of the prior 252 days, ≤5% zero-volume days, median traded value ≥ USD 100k (2026 dollars). "
                     "Index is total return for India, Brazil and US, price-only elsewhere. Stocks per start (median): "
                     + ", ".join(f"{LABEL[m].split(' (')[0]} {s.loc[m, 'stocks_per_start']:.0f}"
                                 for m in ["india"] + FOREIGN) + ".", ST["n"]),
           Spacer(0, 2),
           Paragraph("Reproduce: <font face='Courier'>python -m ruin.v6.xmarket build run tables floor</font> (v6 "
                     "statistics), then <font face='Courier'>python -m ruin.v8.compare_figures</font> and "
                     "<font face='Courier'>python -m ruin.v8.compare_pdf</font>. Figure data: "
                     "outputs/v8_compare/figure_data_*.csv.", ST["n"])]
    doc.build(el)
    print("wrote", OUT / "india_vs_markets_summary.pdf")


if __name__ == "__main__":
    build()
