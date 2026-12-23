#!/usr/bin/env bash
# Train RMA4 (CPG prior) on a high-memory GPU.
#
# Defaults are intentionally larger than the original 1024-env run:
#   4096 bots per iteration, 24 control steps per bot,
#   16000 PPO iterations.
#
# This interprets "16000 steps" as 16000 PPO iterations. Each iteration
# collects NUM_ENVS * NUM_STEPS_PER_ENV = 98,304 transitions.
# Set MAX_ITERS=... if you meant a different budget.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PY="${PY:-python}"
TASK="${TASK:-xTerra-Mjlab-Velocity-RMA4-Dhav1w}"
DEVICE="${DEVICE:-cuda:0}"
NUM_ENVS="${NUM_ENVS:-4096}"
MAX_ITERS="${MAX_ITERS:-16000}"
NUM_STEPS_PER_ENV="${NUM_STEPS_PER_ENV:-24}"
EXPERIMENT="${EXPERIMENT:-mjlab/dhav1w/rma4}"
RUN_NAME="${RUN_NAME:-rma4_${NUM_ENVS}x${MAX_ITERS}_$(date +%Y%m%d_%H%M%S)}"
WARM_START="${WARM_START:-checkpoints/rma3_phase1_model_4999.pt}"
if [ "$WARM_START" = "none" ] || [ "$WARM_START" = "None" ]; then
  WARM_START=""
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

ARGS=(
  scripts/mjlab/train.py
  --task "$TASK"
  --num_envs "$NUM_ENVS"
  --num_steps_per_env "$NUM_STEPS_PER_ENV"
  --max_iterations "$MAX_ITERS"
  --device "$DEVICE"
  --logger tensorboard
  --headless
  --experiment_name "$EXPERIMENT"
  --run_name "$RUN_NAME"
)
if [ -n "$WARM_START" ] && [ -f "$WARM_START" ]; then
  ARGS+=(--warm_start "$WARM_START")
fi

echo "[rma4] task        : $TASK"
echo "[rma4] bots/iter   : $NUM_ENVS"
echo "[rma4] steps/bot   : $NUM_STEPS_PER_ENV"
echo "[rma4] iterations  : $MAX_ITERS"
echo "[rma4] transitions : $((NUM_ENVS * NUM_STEPS_PER_ENV)) per iteration"
echo "[rma4] warm start  : ${WARM_START:-none}"
exec "$PY" "${ARGS[@]}" "$@"
