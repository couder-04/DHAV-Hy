#!/usr/bin/env bash
# Live viewer for the included RMA4-2000 checkpoint on flat ground.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
export MUJOCO_GL="${MUJOCO_GL:-glfw}"
exec "${PY:-python}" scripts/eval_policy_dhav1w.py \
  --policy checkpoints/rma4_2000/final.pt \
  --terrain flat --axes forward --vx 3.0 4.0 4.5 \
  --duration 8 --transient 2.5 --viewer "$@"
