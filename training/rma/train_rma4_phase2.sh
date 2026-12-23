#!/usr/bin/env bash
# Phase 2: train phi(history) -> z_target = mu(e_t) for the RMA4 checkpoint.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PY="${PY:-python}"
TASK="${TASK:-xTerra-Mjlab-Velocity-RMA4-Dhav1w}"
DEVICE="${DEVICE:-cuda:0}"
PHASE2_ITERS="${PHASE2_ITERS:-3000}"
PHASE2_ENVS="${PHASE2_ENVS:-512}"
OUT="${OUT:-submission_rma4_16000}"

if [ -z "${PHASE1:-}" ]; then
  PHASE1="$(find logs/him_rsl_rl/mjlab/rma4/rma4 -name 'model_*.pt' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)"
fi
if [ -z "${PHASE1:-}" ] || [ ! -f "$PHASE1" ]; then
  echo "ERROR: no Phase-1 checkpoint found. Set PHASE1=path/to/model_XXXX.pt" >&2
  exit 1
fi

echo "[rma4-phase2] phase1=$PHASE1"
echo "[rma4-phase2] iters=$PHASE2_ITERS envs=$PHASE2_ENVS"
exec "$PY" scripts/train_rma4_phase2.py \
  --task "$TASK" \
  --phase1 "$PHASE1" \
  --iters "$PHASE2_ITERS" \
  --num-envs "$PHASE2_ENVS" \
  --steps-per-iter 48 \
  --device "$DEVICE" \
  --out "$OUT" \
  "$@"
