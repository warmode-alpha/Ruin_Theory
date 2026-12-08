#!/usr/bin/env bash
# Build the v9 cross-market paper and two-page summary. Run from repo root or here.
set -e
cd "$(dirname "$0")"
(cd ../.. && PYTHONPATH=src python3 -m ruin.v9.numbers && PYTHONPATH=src python3 -m ruin.v9.figures)
for f in xmarket_paper summary; do
  pdflatex -interaction=nonstopmode $f >/dev/null
  [ $f = xmarket_paper ] && bibtex $f >/dev/null
  pdflatex -interaction=nonstopmode $f >/dev/null; pdflatex -interaction=nonstopmode $f >/dev/null
done
echo built xmarket_paper.pdf summary.pdf
