# Referee pass on v4.2 (1 Dec 2026)

**Rating: 8/10 for Pacific-Basin Finance Journal.** It would be about 6.5/10 at a top general journal. Most of the gap is not fixable with this dataset.

## Strengths
- Survivorship-free data, with point-in-time eligibility, size and (now) index membership. The survivorship decomposition all comes from one database, and the Nifty 50 result is striking: 7.3% vs 0.0%.
- The mechanism is identified rather than inferred from fit. The i.i.d. bootstrap matches GBM, and the model/empirical ratio rises monotonically with block length.
- The out-of-sample test is honest. It separates what a modeller can fix (single-stock level, ranking) from what they cannot (the timing of portfolio ruin).
- Inference is candid about the overlapping windows: MBB and effective-N intervals, cohort ranges, and 5–10y results labelled as descriptive.
- Practical outputs: multipliers, the monthly-return-volatility fix, the surveillance override and the exit-rule verdict.

## Fixed in this pass
| Issue | Change |
|---|---|
| Revision-history language ("an earlier version of this paper…") in 5 places | Removed. The Yahoo comparison is now framed as a replication. |
| Abstract about 360 words | Rewritten to about 210 words, leading with the findings. |
| In-sample "understate 2–6×" sat awkwardly next to the out-of-sample result | Qualified as "with full-sample parameters" in the abstract, introduction and conclusion. |
| Main text too long | Exit-rule detail moved to Appendix A. The main text keeps a one-paragraph summary. |
| Anonymised version needed | `\ANON` switch: anonymised, double-spaced, line-numbered build. |

## Remaining weaknesses (not fixable now)
1. **One market, one dominant crisis.** Portfolio results depend on 2008 and 2017–19. External validity needs a second survivorship-free market (for example CRSP or other Asian markets).
2. **Few independent long windows** (about 2 at 10 years). This is stated, and cannot be cured with 21 years of data.
3. **No dependence model that forecasts.** The block bootstrap is diagnostic, and out of sample no unconditional model times ruin. A regime-switching or conditional model with macro or market-state inputs is the natural next paper.
4. **Breadth.** The paper answers about six questions. A referee may ask to cut exit rules or surveillance into a companion note.
5. **Index membership.** It is rebuilt from releases with 92% of changes matched. It is validated against the proxy (Jaccard 0.79), but it is not an official history.
6. **Pledging.** No historical data, so it is not used.
