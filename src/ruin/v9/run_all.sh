#!/usr/bin/env bash
# v9: rebuild every cross-market statistic on fresh data, then the robustness layer.
# Needs: Prowess panel (python -m ruin download; clean --skip-audit; python -m ruin.v4.run panel) and Yahoo raw
# files (python -m ruin.v6.xmarket_data universe prices).  The v6/v7 scripts write to outputs/tables/v6, v7; their
# fresh outputs are copied to outputs/tables/v9 and the committed v6/v7 files are restored, so history is kept.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH=src
A="india india_survivors brazil korea taiwan indonesia south_africa us"
python3 -m ruin.v6.xmarket build $A in_yahoo china
python3 -m ruin.v6.xmarket run tables $A
python3 -m ruin.v6.xmarket floor india brazil korea taiwan indonesia south_africa us
python3 -m ruin.v6.hyp_quickstats
python3 -m ruin.v6.hyp_sequence
python3 -m ruin.v7.hyp_stock_stats
python3 -m ruin.v7.hyp_dist_stats
mkdir -p outputs/tables/v9
cp outputs/tables/v6/{xmarket_summary,xmarket_floor,hyp_quickstats,hyp_sequence_tests}.csv outputs/tables/v9/
cp outputs/tables/v7/{hyp_stock_stats,hyp_dist_stats}.csv outputs/tables/v9/
git checkout -- outputs/tables/v6 outputs/tables/v7 outputs/tables/paper
python3 -m ruin.v9.robust usd ci surv vr
echo "v9 pipeline done"
