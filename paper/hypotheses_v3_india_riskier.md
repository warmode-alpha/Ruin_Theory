# Why is India riskier than Brazil, China and Indonesia? Testable hypotheses (v3, 2026-12-07)

Live doc: https://claude.ai/artifact/1aBNpd7qHKJhDrcckjKkqx (builds on v2: https://claude.ai/artifact/RP7j6UUVhrYqkF77VMqDWg).
Numbers: `outputs/tables/v7/hyp_stock_stats.csv` (`python -m ruin.v7.hyp_stock_stats`), `outputs/tables/v7/hyp_dist_stats.csv`
(`python -m ruin.v7.hyp_dist_stats`), `data/external/worldbank/wdi_4mkts_2005_2024.csv`.

## Headline

India is not riskier day to day: SD, MAD and semi-deviation sit inside the peer range (China is the most volatile).
India is riskier because losses build for 1-3 years. Broad market (EW, Yahoo survivors, all four markets alike):

| Measure | India | Brazil | China | Indonesia |
| --- | --- | --- | --- | --- |
| Typical stock SD / MAD / semi-dev, % | 41.9 / 29.9 / 28.1 | 37.7 / 27.5 / 26.6 | 46.1 / 33.3 / 32.7 | 42.8 / 29.5 / 28.7 |
| Broad market SD / semi-dev, % | 22.3 / 17.2 | 21.6 / 16.1 | 30.0 / 23.2 | 22.4 / 17.0 |
| Variance ratio 3m / 1y | 1.93 / 2.83 | 1.41 / 0.75 | 1.52 / 1.12 | 1.59 / 2.05 |
| Downside variance ratio 1y | 2.79 | 0.63 | 0.71 | 1.77 |
| 1-year downside deviation, % | 28.7 | 12.7 | 19.5 | 22.7 |
| Broad market P(halve in 5y), % | 19.9 | 7.7 | 7.9 | 8.8 |
| ... days shuffled / 3-month blocks shuffled, % | 0.6 / 10.5 | 0.9 / 6.5 | 6.7 / 14.8 | 3.1 / 11.0 |
| 30-stock floor all / top-100, % | 15.8 / 7.9 | 6.4 / 6.4 | 8.3 / 8.7 | 6.4 / 7.5 |
| Delayed beta share (below top 100) | 0.25 | 0.31 | 0.11 | 0.19 |
| Stock-days at a price limit, % | 2.1 | - | 3.8 | 0.8 |

Beyond-quarter dependence (actual minus 3-month-block ruin): India +9.4pp, Brazil +1.2, Indonesia -2.2, China -6.9 (mean-reverts).
Macro (WDI 2005-24): India NPLs mean 5.6%, peak 10.0% (2017), >5% 2015-21 (peers peak 1.9-6.3); CPI 6.6% (highest);
market cap/GDP 98% (SD 28) vs 44-60%; GDP growth 6.3% (SD 3.3).

## Chain (ordered; each link falsifiable)

1. Macro trigger: H1 slow domestic credit cycle (preferred) vs H2 valuation bust.
2. Policy response: H3 RBI cannot ease (inflation, CAD): hikes 2010-11 to 8.5%, 2013-14 to 8.0%, Jun/Aug 2018; cuts only Jan 2015, Feb 2019.
3. Micro carrier: H4 credit-dependent small-cap earnings (preferred) vs H5 slow diffusion (weakened: Brazil lags more),
   H6 bands/T2T/ASM (weakened: China more limit hits, half the floor), H7 forced selling (weakened: persistence symmetric).
4. Distribution signature: daily SD/MAD/semi-dev normal; variance ratios and downside deviation rise with horizon.
5. Ruin: 30% falls become 50% falls.

Each hypothesis's mechanism, prediction, test, data and falsifier are in the live doc.

## Test order (not yet run; author picks)

A. H1/H2/H3 event study + 4-market monthly panel (NPL, bank credit, policy rates, CPI, foreign flows; free data).
B. H5/H6 (data in hand): lead-lag residual VRs; floor without limit-heavy stocks, India vs China.
C. H4 + H2 decomposition: needs Prowess balance sheets, EPS, P/E export.
D. Counterfactual floor: share of the 15.8% vs 6.4-8.3% gap explained.

Caveats: Yahoo = survivors only (India floor 18.6% Prowess vs 15.8% Yahoo); China = random 2,000 of 5,222 SSE/SZSE;
Brazil/Indonesia ~110 eligible stocks so "top 100" = top half; index window from 2007-09 (China peak).
