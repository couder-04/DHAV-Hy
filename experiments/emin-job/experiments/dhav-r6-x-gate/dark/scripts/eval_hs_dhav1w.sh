#!/usr/bin/env bash
# Evaluate a DHAV-1W high-speed policy across the whole trained command range
# and write the figure set.
#
#   scripts/eval_hs_dhav1w.sh <checkpoint.pt>
#   VIEWER=1 scripts/eval_hs_dhav1w.sh <checkpoint.pt>    # watch it live
#   TERRAIN=1 scripts/eval_hs_dhav1w.sh <checkpoint.pt>   # + terrain pass
#
# Two passes, because one set of settings cannot serve both questions:
#
#   1. Speed battery on flat: the full command box (vx -2..3, vy +-1.5,
#      wz +-2) plus the zero-velocity base-pose sweeps. Flat is an infinite
#      plane, so an 8 s rollout at 3 m/s (24 m) stays on it.
#
#   2. Terrain pass, opt-in, at <=2 m/s: the bounded terrains cannot be driven
#      fast and still measure what they claim -- the uneven bump field is only
#      +-7.7 m (crossed in ~2.5 s at 3 m/s, after which the robot is on flat
#      ground beyond it) and the stairs have a 1.0 m run-up (first riser ~0.3 s
#      in, inside the discarded transient).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <checkpoint.pt> [extra eval args...]" >&2
  exit 2
fi
CKPT="$1"; shift
[[ -e "$CKPT" ]] || { echo "no such policy: $CKPT" >&2; exit 2; }

# Override with PY=... if your interpreter is not on PATH.
PY="${PY:-python}"
RUN="$(basename "$(dirname "$CKPT")")"
STEM="$(basename "${CKPT%.*}")"
OUT="${OUT:-$REPO/analysis/hs_dhav1w/$RUN/$STEM}"

VIEW=()
if [[ -n "${VIEWER:-}" ]]; then
  VIEW=(--viewer)
  # The passive viewer closes itself after ~4 s under Wayland on this laptop;
  # forcing the x11 GLFW variant keeps it alive.
  export PYGLFW_LIBRARY_VARIANT=x11
  unset WAYLAND_DISPLAY
fi

echo "[eval] policy : $CKPT"
echo "[eval] out    : $OUT"

# --- pass 1: full command range, flat ---
"$PY" scripts/eval_policy_dhav1w.py \
  --policy "$CKPT" \
  --terrain flat \
  --axes forward lateral yaw pose \
  --vx -2.0 -1.0 -0.5 0.0 0.5 1.0 1.5 2.0 2.5 3.0 \
  --vy -1.5 -1.0 -0.5 0.0 0.5 1.0 1.5 \
  --wz -2.0 -1.5 -1.0 -0.5 0.0 0.5 1.0 1.5 2.0 \
  --duration 8 --transient 2.5 \
  --out "$OUT/flat" \
  "${VIEW[@]}" "$@"

# --- pass 2: terrain, reduced speed ---
if [[ -n "${TERRAIN:-}" ]]; then
  "$PY" scripts/eval_policy_dhav1w.py \
    --policy "$CKPT" \
    --terrain all \
    --axes forward lateral yaw \
    --vx -1.5 -0.5 0.0 0.5 1.0 1.5 2.0 \
    --vy -1.0 -0.5 0.0 0.5 1.0 \
    --wz -1.5 -0.5 0.0 0.5 1.5 \
    --duration 6 --transient 2.0 \
    --out "$OUT/terrain" \
    "${VIEW[@]}" "$@"
fi

echo
echo "[eval] figures:"
find "$OUT" -name "*.png" | sort | sed 's/^/  /'
echo "[eval] tables : $OUT/*/runs.csv, $OUT/*/summary.csv"
