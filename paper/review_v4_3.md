# Independent review of v4.3: modeller paper and retail note

Reviewer: Claude (independent referee pass), 1 December 2026.
Files reviewed: `paper/latex/main.pdf` (34 pp), `internet_appendix.pdf` (9 pp), `retail.pdf` (8 pp), commit `c7de703` on branch `claude/project-thread-cczoc4`.
Earlier reviews: v3 rated 6/10, v4.2 rated 7.5/10.

## Ratings

| Paper | Audience | Rating | Self-rating |
|---|---|---|---|
| Risk-modeller paper + Internet Appendix | PBFJ-type journal referee | **8.0 / 10** | 8.5 |
| Retail-investor note | Indian retail investors, judged as investor education | **7.0 / 10** | none |

**Modeller paper.** Every v4.2 item was fixed. The zero-drift rerun (Table 7) shows the 1-year portfolio shortfall survives (GBM capture 0.18–0.38). AR(1)/AR(5)-GARCH close about half of it. Multipliers now come from out-of-sample tests. The abstract is 187 words. This is a solid PBFJ submission. My estimate of the odds: about 80% to get past the desk and about 45% to be accepted after revisions.

It is 8.0 and not 8.5 because the headline is still an in-sample result. A modeller who forecasts from trailing data is roughly calibrated for portfolios (gap 1 below), and the paper does not yet say that up front.

**Retail note.** It is clear, honest about limits and well structured. Its checklist is actionable. It loses points for two claims that go further than the evidence (gaps A and B), for jargon left in its figures, and for being about twice the length most retail readers will finish.

## Modeller paper: remaining gaps

| # | Gap | Fix | Rating gain | Expected effect | Effort |
|---|---|---|---|---|---|
| 1 | The headline "models capture 18–42% of 1-year portfolio ruin" is in-sample (full-history fits). Out of sample, zero-drift daily GBM has multiplier 1.0 for 3- and 10-stock portfolios at 1 year (Table 11). The paper explains this as offsetting errors, but only in Sec. 6.5–6.6. | State both in the abstract and intro: in-sample the dynamics miss 60–80%; out of sample the level is right on average but for the wrong reason and with negative timing. | +0.3 | No new numbers; removes the referee objection most likely to drive a "major revision" | 0.5 day |
| 2 | AR-GARCH is fitted in-sample only. The paper concludes that a long-memory or regime model is needed but fits none. | Fit AR(5)-GARCH out of sample on trailing 3 years (Table 10 design). Optionally fit a 2-state Markov-switching or HAR model. | +0.3 | AR-GARCH OOS probably reaches 0.5–0.7 of realised 1-year portfolio ruin, with the same timing failure (guess). A regime model is the only candidate for timing. | 1 day (AR-GARCH OOS); 3 days (regime) |
| 3 | Table 7 uses a 400-stock subsample, so its single-stock empirical rates (38.9%, 49.3%) differ from Table 2 (37.9%, 48.1%) with no note. | Add one line to the table note. | +0.05 | Avoids a "numbers don't match" comment | 10 min |
| 4 | Data and code availability: Prowess is licensed, and the code is "available from the author". | Post the code and the derived (non-licensed) tables on GitHub or Zenodo with a DOI; cite it in the paper. | +0.1 | Raises referee trust; increasingly expected at Elsevier journals | 0.5 day |
| 5 | Ten-year results rest on about two independent windows and one crisis. | Nothing more to fix; it is already disclosed and framed as descriptive. | 0 | Accepted limitation | none |

With 1–4 done, the rating rises to about 8.5–8.7, and acceptance odds at PBFJ to about 50–55% (judgment, not data).

## Retail note: remaining gaps

| # | Gap | Fix | Rating gain | Effort |
|---|---|---|---|---|
| A | Section 9 says to treat a tool's "1 in 50" small-cap halving estimate "as a floor". The out-of-sample multiplier for daily-vol portfolio forecasts is about 1.0 (Table 11), so this overstates the evidence. | Say the estimate is roughly right on average but badly wrong in timing: it is lowest just before crashes. | +0.4 | 15 min |
| B | "Default to the index … beat every stop-loss rule" and Table 5 compare medians only. Holding a single stock has the highest mean (4.06 vs 3.22). Table 5 also shows the index's worst 10% as 3.22, which reads as "the index never does worse than 3.2x". | Add a line saying holding had the highest average but the worst typical and worst-case outcomes. Show the index's spread across start months (or drop its P10/P90). | +0.4 | 1 hour |
| C | Jargon left in figures: "P(ruin)", "first passage", "CE(2)", "TRI", "10th–90th pct". | Relabel the axes and legends in plain words; drop CE from Fig. 4. | +0.3 | 1 hour |
| D | It is 8 pages; retail readers finish 4–5. | Cut Sections 6–7 to a short box each; merge Tables 1 and 2; move Figure 2 to an online version. Target about 1,800 words. | +0.3 | 0.5 day |
| E | No outlet chosen. | Publish on SSRN alongside the paper, then pitch a short version to Mint, Moneylife or the CFA Institute Enterprising Investor blog. | n/a | n/a |

With A–D done, the rating rises to about 8.3.

## Order of work

1. Modeller gaps 1 and 3 and retail gaps A and B: about one day; they fix accuracy.
2. Modeller gap 2 (AR-GARCH out of sample): one day.
3. Retail gaps C and D, then modeller gap 4.
4. Submit to PBFJ. Post the retail note on SSRN at the same time.
