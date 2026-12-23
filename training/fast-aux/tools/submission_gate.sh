#!/usr/bin/env bash
# Submission gate for one policy folder (final.pt + deploy.yaml), judged the way the policy will be used:
#   1. the organisers' export check
#   2. the official script, flat battery (forward to 8 m/s) + terrain pass, one policy object, never reset
#   3. the suite's farm_speed (driver-steered courses) + the full suite gate
#
#   tools/submission_gate.sh <policy_dir> <out_dir> [workers]
#
# Needs SIM_REPO and SUITE_REPO (or ../dark and ../environments) and python in PY (default: python).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POL="$(cd "$1" && pwd)"; OUT="$(mkdir -p "$2" && cd "$2" && pwd)"; WORKERS="${3:-10}"
SIM_REPO="$(cd "${SIM_REPO:-$HERE/../dark}" && pwd)"; SUITE_REPO="$(cd "${SUITE_REPO:-$HERE/../environments}" && pwd)"
PY="${PY:-python}"
ASSETS="$(cd "$HERE" && "$PY" -c 'from fast_aux.paths import assets_dir; print(assets_dir())')"
NAME="$(basename "$POL")"

echo "== 1. export check"
(cd "$SIM_REPO" && "$PY" scripts/export_final.py --check "$POL/final.pt") | tail -1

echo "== 2. official script (flat + terrain)"
EVAL_SH="$(ls "$SIM_REPO"/scripts/eval_hs_*.sh | head -1)"
(cd "$SIM_REPO" && TERRAIN=1 PY="$PY" OUT="$OUT/official_raw" "$EVAL_SH" "$POL/final.pt" \
    --vx -2 -1 -0.5 0 0.5 1 1.5 2 2.5 3 4 5 6 7 8 > "$OUT/official.log" 2>&1)
mkdir -p "$OUT/official"
cp "$OUT/official_raw/flat/runs.csv" "$OUT/official/${NAME}_flat_runs.csv"
cp "$OUT/official_raw/terrain/runs.csv" "$OUT/official/${NAME}_terrain_runs.csv"
"$PY" "$HERE/tools/summarize_official.py" "$OUT/official"

echo "== 3. farm_speed + suite gate"
(cd "$SUITE_REPO" && "$PY" -m envsuite run --policy "$POL/final.pt" --deploy "$POL/deploy.yaml" --farm farm_speed \
    --no-video --workers "$WORKERS" --assets-dir "$ASSETS" --out "$OUT/farm" > "$OUT/farm.log" 2>&1)
"$PY" "$HERE/tools/summarize_farm.py" "$OUT/farm"
