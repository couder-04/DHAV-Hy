#!/usr/bin/env bash
# Quick gate: only the five driver-steered farm courses, K episodes each (default 6), then the per-course table.
# Pass bar: every run finished (no fall, no lane exit) and no torque run over 80 % longer than 0.10 s.
#
#   tools/course_gate.sh <policy_dir> <out_dir> [episodes] [workers]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POL="$(cd "$1" && pwd)"; OUT="$(mkdir -p "$2" && cd "$2" && pwd)"; K="${3:-6}"; WORKERS="${4:-15}"
SUITE_REPO="$(cd "${SUITE_REPO:-$HERE/../environments}" && pwd)"; PY="${PY:-python}"
ASSETS="$(cd "$HERE" && "$PY" -c 'from fast_aux.paths import assets_dir; print(assets_dir())')"
(cd "$SUITE_REPO" && "$PY" -m envsuite run --policy "$POL/final.pt" --deploy "$POL/deploy.yaml" --farm farm_speed \
    --scenarios course_flat,course_grass,course_marble,course_bumps_5cm,course_bumps_10cm --episodes "$K" \
    --no-video --workers "$WORKERS" --assets-dir "$ASSETS" --out "$OUT" > "$OUT.log" 2>&1)
"$PY" "$HERE/tools/summarize_farm.py" --table "$OUT"
