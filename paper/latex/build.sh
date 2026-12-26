#!/bin/sh
# Build main paper, Internet Appendix, anonymised manuscript and retail-investor note (cross-references need two passes).
set -e
cd "$(dirname "$0")"
for f in main internet_appendix main internet_appendix; do pdflatex -interaction=nonstopmode $f >/dev/null || true; done
bibtex main >/dev/null; bibtex internet_appendix >/dev/null || true
for f in main internet_appendix main internet_appendix; do pdflatex -interaction=nonstopmode $f >/dev/null || true; done
pdflatex -interaction=nonstopmode manuscript_anon >/dev/null || true; bibtex manuscript_anon >/dev/null
pdflatex -interaction=nonstopmode manuscript_anon >/dev/null || true; pdflatex -interaction=nonstopmode manuscript_anon >/dev/null || true
pdflatex -interaction=nonstopmode retail >/dev/null || true; pdflatex -interaction=nonstopmode retail >/dev/null || true
for f in long_main long_appendix long_main long_appendix; do pdflatex -interaction=nonstopmode $f >/dev/null || true; done
bibtex long_main >/dev/null; bibtex long_appendix >/dev/null || true
for f in long_main long_appendix long_main long_appendix; do pdflatex -interaction=nonstopmode $f >/dev/null || true; done
for f in main internet_appendix manuscript_anon long_main long_appendix retail; do echo "$f: $(pdfinfo $f.pdf | grep Pages)"; grep -c "undefined" $f.log || true; done
