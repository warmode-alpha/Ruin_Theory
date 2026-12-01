#!/bin/sh
# Build main paper, Internet Appendix and anonymised manuscript (cross-references need two passes).
set -e
cd "$(dirname "$0")"
for f in main internet_appendix main internet_appendix; do pdflatex -interaction=nonstopmode $f >/dev/null || true; done
bibtex main >/dev/null; bibtex internet_appendix >/dev/null || true
for f in main internet_appendix main internet_appendix; do pdflatex -interaction=nonstopmode $f >/dev/null || true; done
pdflatex -interaction=nonstopmode manuscript_anon >/dev/null || true; bibtex manuscript_anon >/dev/null
pdflatex -interaction=nonstopmode manuscript_anon >/dev/null || true; pdflatex -interaction=nonstopmode manuscript_anon >/dev/null || true
for f in main internet_appendix manuscript_anon; do echo "$f: $(pdfinfo $f.pdf | grep Pages)"; grep -c "undefined" $f.log || true; done
