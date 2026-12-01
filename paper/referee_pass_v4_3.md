# Referee pass, v4.3 (Dec 2026)

Response to the external review of v4.2 (7.5/10, https://claude.ai/artifact/3ukL6oeDYnnbUdkZ9fLGiD).

| Review item | Change in v4.3 | Where |
|---|---|---|
| Headline "15–29% capture" depends on positive drift | All models rerun at zero drift on the block-length units. The 1-year shortfall survives (GBM0 capture 0.18–0.38, GARCH0 0.28–0.42 for 3–10 stocks). At 3–5 years most of the gap is drift (GBM0 0.59–0.93). Claims in abstract, intro and conclusion now rest on the 1-year result. | Sec. 6.3, Table 7 |
| Multipliers were in-sample | Replaced by out-of-sample multipliers (realised / trailing-3y zero-drift forecast) by size class, barrier and horizon. | Sec. 6.6, Table 11 |
| No explicit dependence model | AR(1)-GARCH and AR(5)-GARCH fitted per unit. They lift 1-year capture to 0.54–0.65 and 0.62–0.71: short-lag AR closes about half of the gap; the rest is at lags of weeks to months. | Sec. 6.3 |
| Too long; abstract over limit; exits and surveillance in main text | Abstract 187 words. Main text ends p. 30 (34 pp with references). Surveillance, exit-rule details, robustness details, data details and four supplementary floats moved to a 9-page Internet Appendix. | `internet_appendix.tex` |

Self-assessment: 8.5/10 for PBFJ.

Remaining weaknesses:
- The AR-GARCH models are fitted in sample only. An out-of-sample AR-GARCH forecaster would be the natural next test.
- Five- and ten-year results rest on about two independent windows.
- Portfolio timing is not forecastable from trailing returns. The paper reports this rather than fixing it; a regime model is the open extension.

## Ratings (Dec 2026)

- **Risk-modeller paper: 8.5/10** for PBFJ. It has a clear contribution, survivorship-free data, mechanism tests, out-of-sample tests and an honest scope. To reach 9: test AR-GARCH out of sample, and add a regime or stress model for portfolio timing.
- **Retail-investor note: 8/10** as a practitioner piece. It is plain, sourced and actionable. To improve it: add a one-page infographic version, an index-fund drawdown comparison (Nifty 50 first-passage odds), and an outside readability check.
