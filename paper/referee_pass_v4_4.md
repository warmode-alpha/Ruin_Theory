# Referee pass, v4.4 (Dec 2026)

Response to the independent review of v4.3 (`/mnt/project-files/reviews/review_v4_3.md`, PR #3). That review rated the modeller paper 8.0/10 and the retail note 7.0/10.

## Modeller paper

| Gap | Change | Where |
|---|---|---|
| 1. Headline was in-sample | The abstract and intro now say "fitted in sample" for the 18–42% result. They also say that out of sample, daily-volatility portfolio forecasts are close on average only because errors offset, and that nothing times ruin. | Abstract, Sec. 1 |
| 2. AR-GARCH in sample only | New out-of-sample test: AR(1)- and AR(5)-GARCH refitted to trailing 3 years. Grid: every second start date; 100 stocks and 100 portfolios of 3 and of 10 per date. Fit failures dropped: 1–4%. | Sec. 6.5, Table 11; `src/ruin/v4/forecast_ar.py` |
| 3. Table 7 vs Table 2 | Table note explains the subsample. | Table 7 |
| 4. Code DOI | `CITATION.cff`, `.zenodo.json`, `RELEASE.md`; paper and title page cite a Zenodo DOI placeholder. | repo root |

AR-GARCH out-of-sample results:
- **Single stocks:** it calibrates a 70% loss within a year (0.88 of realised, vs 0.46 for daily GBM) and a 90% loss better than GBM-m (0.44 vs 0.22). AUC 0.78.
- **Portfolios:** it overstates one-year halving by 1.4× (3 stocks) to 2.7× (10 stocks). Timing correlation is between −0.15 and 0.06.
- **Conclusion:** explicit short-memory dependence does not solve portfolio timing. A regime model remains the open extension.

Self-rating: **8.5/10**. To reach 9: mint the DOI, and add a regime-switching forecaster.

## Retail note

| Gap | Change |
|---|---|
| A. "Floor" claim | Now: "roughly right on average, wrong in timing (highest just after crashes, lowest before the next fall)". |
| B. Medians only; index P10 = 3.22 | The stop-loss table shows mean, median, worst and best 10%. The index row shows its spread across purchase months (2.42–4.03; lowest month 1.86). The text says holding had the highest average but the lowest typical result and the worst bad case. |
| C. Jargon in figures | New figures from `python -m ruin.v4.retail`: plain labels, no P(ruin), CE, TRI or first passage. |
| D. Length | 5 pages, about 1,650 words. The size and survivor tables are merged into one; two sections became boxes. |
| Extras | Nifty 50 comparison: the index halved within 10 years for 3.8% of start months, all bought just before 2008. One-page infographic `outputs/figures/retail_infographic.pdf`. |

Self-rating: **8.3/10**. To improve further: an outside readability test, and placement on SSRN plus a short piece for Mint, Moneylife or Enterprising Investor (review item E).
