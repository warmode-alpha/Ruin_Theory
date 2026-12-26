**Verdict.** The paper is publishable, but not on the claim it leads with today. Measuring the chance of touching a loss before the horizon is an established field called intra-horizon risk, and our draft did not cite it. The mechanism we report, serial dependence breaking daily-to-horizon scaling, is also known for market indices. What I did not find in print is a test of these probabilities on individual stocks and small portfolios, with failed firms included, for losses of 50% or more over one to ten years. That is the paper.

## What others cover, and where we differ

| Paper | What it covers | What ours adds |
|---|---|---|
| [Kritzman and Rich 2002](https://doi.org/10.2469/faj.v58.n3.2541) (not read in full) | Defines the within-horizon probability of loss; it rises with the horizon | Observed frequencies for real stocks, including failed ones |
| [Boudoukh et al. 2004](https://doi.org/10.2139/ssrn.520805) (not read in full) | MaxVaR: value-at-risk of the worst point on the path | Deep losses over years |
| [Bakshi and Panayotov 2010](https://doi.org/10.1016/j.jfineco.2009.01.003) (not read in full) | First-passage risk under jump models; results vary widely by model | A test of which models match what happened |
| [Farkas, Mathys and Vasiljević 2021](https://doi.org/10.1111/mafi.12302) | S&P 500 and Brent; path risk 5–10% above end-point risk at 10 days | At three years, ten-stock portfolios touch −50% about 16 times as often as they end there; fitted models say 1.8–2.9 |
| [Wang, Yeh and Cheng 2011](https://doi.org/10.1016/j.jbankfin.2010.09.028) (not read in full) | 47 markets, 10- and 30-day VaR; serial dependence is the main reason scaling fails | The same mechanism by firm size, for small portfolios, and its failure out of sample |
| [Bailey and López de Prado 2015](https://doi.org/10.21314/jor.2015.317) | 26 hedge fund indices; ignoring autocorrelation understates drawdown by up to about 70% | Single stocks, out-of-sample tests; short-lag dependence closes only about half the gap |
| [Müller and Pflug 2001](https://doi.org/10.1016/s0167-6687%2801%2900063-4) (not read in full) | Insurance ruin theory with dependent claims; asymptotic results | The empirical, finite-horizon counterpart for equity investors |
| [Petajisto 2023](https://doi.org/10.2139/ssrn.4541122) | US stocks since 1926; the median stock lags the market by 7.9% over ten years | Probability of touching a loss, not median return |
| [Mauboussin and Callahan 2025](https://www.eatonvance.com/content/dam/im/assets/publication/thought-leadership/consilient-observer/article_drawdownsandrecoveries.pdf) | 6,500 US stocks; median worst drawdown 85%. Excludes bankruptcies | Probability from the purchase date, failures included |
| [Martin and Shi 2025](https://www.fmg.ac.uk/sites/default/files/2025-10/DP936.pdf) | Option-based crash forecasts for S&P 500 stocks, up to 12 months, end-point losses | Stocks without options, path losses, longer horizons |
| [Ranse 2025](https://arxiv.org/abs/2603.19380) | Survivorship bias in India's Smallcap 250: 4.9 points a year of return | The same bias measured in deep-loss probabilities |

## What we can claim

1. **First of its kind, to our knowledge:** a survivorship-free test of multi-year first-passage loss probabilities on individual stocks and concentrated portfolios.
2. **End-point measures miss almost all portfolio ruin.** Over five years, 23.2% of ten-stock portfolios touch −50% but only 0.4% end there. For single stocks the multiple is about 2, which is what a driftless random walk gives.
3. **Model errors depend on the regime.** Single-stock halving is forecast well. For small portfolios no fixed model is right both with and without 2008, and nothing tested predicts the timing.
4. **Survivorship matters most in the deep tail.** Today's Nifty 500 list shows a 3.6% chance of a 90% loss in ten years; the full universe shows 21.0%.

We should stop presenting as new: the ruin measure itself, the idea that dependence breaks scaling, and that stop-losses need serial dependence to work.

## Gaps found, and what was done

| Gap | Fix |
|---|---|
| The one-year portfolio result leans on 2008 | Tested with the crash removed from both models and data. Daily scaling still understates halving, by 2–3 times instead of 2–7. Models with dependence now overstate it. The paper's claim is changed to match |
| Two forecast tests disagreed (0.97 and 0.30) | One design for both. The cause is the 2007–08 start dates, not the window length |
| The −30% delisting return is a US figure | 132 of 399 failed firms kept trading on BSE. Using those prices moves no result by more than 0.1 points |
| Touch-versus-end multiples had no benchmark | Fitted models give 1.8–2.9 at three years against 16 in the data |
| 53 pages, five stories | Cut to 25 pages on one question. The long version is kept |
| Few independent long windows | Weight moved to one to five years; ten-year results are descriptive. More data is the only full fix |

## Which paper, and where

Lead with the risk-modeller paper, now cut to one question: do risk models get multi-year path losses right for concentrated stock positions? Move hedging and surveillance to a practitioner paper built on v10. Keep the seven-market paper as the follow-up, since its foreign data still lack failed firms.

| Journal | For | Against |
|---|---|---|
| **Pacific-Basin Finance Journal** (recommended) | Asia-Pacific scope; impact factor 5.4; AI help with code and analysis allowed if declared | [US$220 fee](https://sampybis.co.uk/journals.html), not refunded on rejection |
| **Journal of Risk** | Closest fit: it published Bailey and López de Prado, and [Mahmoud 2016](https://doi.org/10.21314/jor.2016.353) | About 10,000 words; [AI use limited](https://www.risk.net/static/risk-journals-submission-guidelines) to organising data, background research and editing |

**AI use is the main submission risk.** Claude wrote much of the code and text. The Journal of Risk rules do not cover that, so it would need the editor's agreement first. [Elsevier](https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals) allows AI for code and analysis with a declaration, but not sections generated without the author's own intellectual contribution. You need to rework the text in your own words and check every result before submitting.

## Steps to submission

1. Rework the text in your own words and check the results.
2. Run the Scopus or Web of Science novelty check.
3. Confirm email, affiliation, funding and CMIE licence terms.
4. Post on SSRN if you want, then submit and pay the fee.

Coverage: Papers without a mark were read as an automatic summary of their text, partial for Martin and Shi, so check an exact number before quoting it. Pacific-Basin's own author guide would not open; its fee comes from a third-party list and should be checked. "To our knowledge" rests on web searches, not a Scopus or Web of Science search, which you should run before submitting.
