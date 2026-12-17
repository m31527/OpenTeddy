#!/usr/bin/env bash
# Run the README Quick Start task 5 times against a running OpenTeddy and
# score each report with check_report.py.
#
#   OPENTEDDY_DIR=~/OpenTeddy OPENTEDDY_URL=http://127.0.0.1:8000 \
#     benchmarks/results/2026-12-17-dgx-spark/run_quickstart.sh
#
# Reports (and any PNGs) a run creates are moved into $OUT/runN/ so the next
# run starts clean. --yes answers approval prompts like a person typing y.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIR="${OPENTEDDY_DIR:-$HOME/OpenTeddy}"
OUT="${OUT:-/tmp/openteddy-quickstart}"
URL="${OPENTEDDY_URL:-http://127.0.0.1:8000}"
PROMPT="Analyze $DIR/examples/sales_sample.csv: monthly revenue trend, top 3 products, one chart. Save as HTML."
rm -rf "$OUT"; mkdir -p "$OUT"
cd "$DIR"
for i in 1 2 3 4 5; do
  mark="$OUT/start$i"; touch "$mark"; sleep 1
  s=$(date +%s)
  OPENTEDDY_URL="$URL" ./openteddy run --local-only --yes "$PROMPT" > "$OUT/run$i.log" 2>&1
  ec=$?; secs=$(( $(date +%s) - s ))
  mkdir -p "$OUT/run$i"
  find . -path ./.venv -prune -o -type f \( -name '*.html' -o -name '*.png' \) -newer "$mark" -print |
    while read -r f; do mv "$f" "$OUT/run$i/"; done
  echo "run=$i exit=$ec secs=$secs" >> "$OUT/summary.txt"
  for f in "$OUT/run$i"/*.html; do
    [ -f "$f" ] && .venv/bin/python -I "$HERE/check_report.py" "$f" >> "$OUT/summary.txt"
  done
done
cat "$OUT/summary.txt"
