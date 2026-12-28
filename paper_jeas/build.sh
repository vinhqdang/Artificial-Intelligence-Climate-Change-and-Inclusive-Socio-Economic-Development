#!/usr/bin/env bash
# Build main.pdf, main_anonymous.pdf and supplement.pdf.
set -e
cd "$(dirname "$0")"
run() { pdflatex -interaction=nonstopmode main.tex >/dev/null; bibtex main >/dev/null; pdflatex -interaction=nonstopmode main.tex >/dev/null; pdflatex -interaction=nonstopmode main.tex >/dev/null; }
python3 build_tables.py >/dev/null
touch anonymous.flag; run; mv main.pdf main_anonymous.pdf; rm -f anonymous.flag; run
pdflatex -interaction=nonstopmode supplement.tex >/dev/null; pdflatex -interaction=nonstopmode supplement.tex >/dev/null
grep -E "^!|undefined" main.log supplement.log || echo "build ok"
