#!/usr/bin/env bash
# Fine-tunes the high-speed network (the step that produced the released high-speed gear).
# Usage: ROOT=<training root> train_highspeed.sh
#   ROOT must contain bundle/code (the trainer: code/ here + the environment package), bundle/args_H18.txt,
#   bundle/warm/warm_ZH5j_149.pt (the parent high-speed checkpoint) and REAL_env.txt.
# One GPU, 8192 envs, 200 PPO iterations. Output: $ROOT/out/ZH5_LAUNCH1/model_199.pt
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"; cd "${ROOT:?set ROOT}"
REAL_ENV=$(cat REAL_env.txt)
SCRIPT=train_tcn.py ROOT="$ROOT" bash "$H/launch_run.sh" ZH5_LAUNCH1 warm/warm_ZH5j_149.pt bundle/args_H18.txt 8192 200 \
  "--tcn_freeze_trunk 0 --xmin 2.5 --roll_w 12.0 --heading_drift_w 8.0 --rw x_lane=-3.0 --kl_anchor 0.15 --lr 4e-5 --s2r_curriculum \"\"" \
  $REAL_ENV SF_ACT_DELAY=0,40 SF_STD_SCHED=0.25,0.23,0.15,200 SF_ENT_END=0.001
# check: actor distribution std must be < 0.30 (released: 0.230)
