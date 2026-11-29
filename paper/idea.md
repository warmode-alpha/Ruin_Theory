# Idea Summary (I)

Input for the research-paper-orchestra workflow. Method and definitions only — **no results here**; all numbers live in `experimental_log.md`.

## Research question
What is the probability of ruin for an undiversified equity investor in India, and how badly do standard risk models underestimate it?

## Definitions
- **Wealth path.** Lump sum W0, buy-and-hold, equal weights at t0 with no rebalancing, no withdrawals, no leverage:
  W_t = W0 · Σ_i (1/n) · P_{i,t} / P_{i,0}, using split- and dividend-adjusted prices.
- **Ruin.** First passage of wealth to a barrier b·W0 within horizon T:
  τ_b = inf{t ≥ 0 : W_t ≤ b·W0}; ruin ⇔ τ_b ≤ T.
  Barriers b ∈ {0.50, 0.30, 0.10} (losses of 50%, 70%, 90%). Horizons T ∈ {1, 3, 5, 10} years (252 trading days/year). Barrier monitored on daily closes.
- **Concentration.** Portfolios of n ∈ {1, 3, 5, 10} stocks drawn at random without replacement.

## Empirical estimator
For each monthly start date s and each draw, record whether min_{s≤t≤s+T} W_t ≤ b·W0. P̂(ruin) = share of (start date, draw) paths that hit the barrier. Paths require full T-year data (see limitations).

## Model-based estimators
1. GBM, closed-form first-passage probability (reflection principle):
   with ν = μ − σ²/2 and a = ln b < 0,
   P(τ_b ≤ T) = Φ((a − νT)/(σ√T)) + exp(2νa/σ²) · Φ((a + νT)/(σ√T)).
2. GBM Monte Carlo (daily steps) — sanity check against (1).
3. Student-t daily log returns (fat tails), MC.
4. GARCH(1,1) volatility clustering, MC.
5. Merton jump-diffusion, MC.
Parameters estimated from each stock's history; simulation estimates reported with standard errors √(p(1−p)/N).

## Comparison
Model / empirical ratios by barrier × horizon × size; rank correlation (Spearman) of empirical P(ruin) with SD, beta vs Nifty 50, historical VaR95, CVaR95, max drawdown; P(ruin) as a function of portfolio size.

## Contributions (hypothesised — to be confirmed or rejected by data)
1. First-passage ruin probabilities for concentrated Indian equity portfolios across barriers and horizons.
2. Quantification of model underestimation (GBM → fat tails → volatility clustering → jumps).
3. Evidence on whether conventional risk rankings agree with ruin-based rankings.

## Known limitations (state in paper)
- Survivorship bias: current Nifty 500 constituents only; delisted/failed stocks absent → empirical P(ruin) is biased **downward**.
- Requiring full-horizon data excludes paths that end in delisting — same direction of bias.
