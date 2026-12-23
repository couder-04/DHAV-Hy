#!/bin/bash
# Re-score a policy with the official suite.   bash tools/evaluate.sh models/r10k_it399/final.pt out/r10k [real]
#   (default)  envsuite run   : the full scored suite (score, gate, falls, contacts)  ~20 min with 6 workers
#   real       envsuite real  : sim2real factor sweeps (30 factors)                    ~20 min with 6 workers
set -euo pipefail
cd "$(dirname "$0")/.."
export DHAV_ASSETS_DIR="$PWD/xterra_loco/mjlab/assets/dhav1w" PYTHONPATH="$PWD/environments:${PYTHONPATH:-}"
PY="${PY:-.venv/bin/python}"; POL=$1; OUT=$2; MODE=${3:-run}; W=${WORKERS:-6}
if [ "$MODE" = real ]; then
  $PY -m envsuite real --policy "$POL" --out "$OUT" --combined 0 --adversarial 0 --vx-max 3.5 --workers "$W"
else
  $PY -m envsuite run --policy "$POL" --out "$OUT" --no-video --plots none --vx-max 3.5 --workers "$W"
  $PY tools/extract_metrics.py "$OUT/results.json" > "$OUT/metrics.json"; echo "summary: $OUT/metrics.json"
fi
