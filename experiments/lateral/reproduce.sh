#!/usr/bin/env bash
# Re-run the whole training chain that produced policy/auto8_it1200:
#   rma4 base (shipped checkpoint) -> c1_selfcoll -> c2_strong -> c4_lateral -> auto8
# Needs a CUDA GPU. Roughly 3-4 GPU-hours of phase-1 training in total on an RTX 5050 laptop GPU (2048 envs; from run timestamps). Stops at the first error.
#
#   bash reproduce.sh            # full chain
#   bash reproduce.sh auto8      # only the last stage (warm start = shipped c4_lateral checkpoint)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
# "from-shipped": every stage warm-starts from the checkpoint shipped in checkpoints/ (configs/*.json).
# default: each stage warm-starts from the previous stage you just trained.
STAGES=(c1_selfcoll c2_strong c4_lateral auto8)
[[ $# -gt 0 ]] && STAGES=("$@")
last_ckpt() { ls -d logs/him_rsl_rl/mjlab/rma4/rma9/*_"$1" | tail -1 | xargs -I{} sh -c 'ls {}/model_*.pt | sort -V | tail -1'; }
WARM=""
for s in "${STAGES[@]}"; do
  W=(); [[ -n "$WARM" ]] && W=(--warm "$WARM")
  if [[ "$s" == "auto8" ]]; then
    # the shipped policy is the iteration-1200 checkpoint, not the last one (late-training drift, see README)
    python scripts/run_stage.py configs/auto8.json --phase1-ckpt-iter 1200 --gate "${W[@]}"
  else
    python scripts/run_stage.py configs/$s.json "${W[@]}"
  fi
  WARM=$(last_ckpt "$s")
done
