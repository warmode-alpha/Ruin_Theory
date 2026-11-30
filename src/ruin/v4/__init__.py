"""v4: analyses added in response to the referee report on the v3 draft.

Modules
  panel      point-in-time size buckets, prices, SME flags, execution data (open / circuit locks)
  inference  start-date block bootstrap, effective-N intervals, crisis and subsample sensitivity
  exits      exit rules vs buy-index-at-start, next-day execution with circuit locks, cash rate, costs, tax
  variants   empirical P(ruin) for sub-populations (size, survivors, filters) and real / relative ruin
  mechanism  variance ratios on investable indices, Dimson / weekly beta, block-length experiment
  predict    multivariate out-of-sample ruin classifier
  run        driver: python -m ruin.v4.run <step>
"""
