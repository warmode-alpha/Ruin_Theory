#!/usr/bin/env bash
# Build the v10 ruin-protection framework note. Needs outputs/tables/v10/*.csv
# (python -m ruin.v10.framework run && python -m ruin.v10.analyze; Prowess data required for those two steps).
set -e
cd "$(dirname "$0")"
(cd ../.. && PYTHONPATH=src python3 -m ruin.v10.numbers && PYTHONPATH=src python3 -m ruin.v10.figures)
pdflatex -interaction=nonstopmode framework >/dev/null; pdflatex -interaction=nonstopmode framework >/dev/null
echo built framework.pdf
