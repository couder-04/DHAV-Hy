#!/bin/bash
# Shared helpers for the retraining recipes. Source this file; run everything from the repo root.
#   stage RUN WARM_CKPT MAX_ITERS LR ENT [STOP_AT_CKPT_ITER]   one PPO phase-1 stage (settings come from recipes/stages/RUN.json)
#   finish NAME PHASE1_CKPT STAGE_JSON [rma9]                   phase 2 (adaptation) + TorchScript export + official envsuite run
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"
export DHAV_ASSETS_DIR="$ROOT/xterra_loco/mjlab/assets/dhav1w"
export PYTHONPATH="$ROOT/environments:${PYTHONPATH:-}"
NUM_ENVS="${NUM_ENVS:-2048}"        # 2048 envs needs about 7 GB of GPU memory; lower it for a smaller card
WORKERS="${WORKERS:-6}"             # CPU workers for the envsuite run (about 1 GB RAM each)

stage_env() {  # export the env vars of a stage spec
  eval "$($PY -I -c "import json,shlex,sys;print(' '.join(f'export {k}={shlex.quote(str(v))}' for k,v in json.load(open(sys.argv[1]))['env'].items()))" "recipes/stages/$1.json")"
}

latest_run() {  # newest run folder for RUN_NAME
  ls -d logs/him_rsl_rl/mjlab/rma4/*/*_"$1" | tail -1
}

stage() {
  local RUN=$1 WARM=$2 ITERS=$3 LR=$4 ENT=$5 STOP=${6:-}
  case "$RUN" in c1_selfcoll|c2_strong|c4_lateral|d1_full_dr) local S=scripts/train_rma9.py TASK=xTerra-Mjlab-Velocity-RMA9-Dhav1w;;
                 *) local S=scripts/train_rma10.py TASK=xTerra-Mjlab-Velocity-RMA10-Dhav1w;; esac
  stage_env "$RUN"
  mkdir -p runs; echo "[stage] $RUN warm=$WARM iters=$ITERS lr=$LR ent=$ENT stop=${STOP:-none}"
  $PY "$S" --task "$TASK" --num_envs "$NUM_ENVS" --max_iterations "$ITERS" --learning_rate "$LR" --entropy_coef "$ENT" \
     --logger tensorboard --run_name "$RUN" --warm_start "$WARM" > "runs/$RUN.phase1.log" 2>&1 &
  local PID=$!
  if [ -n "$STOP" ]; then   # the model was taken from a longer run that was stopped once this checkpoint existed
    until ls logs/him_rsl_rl/mjlab/rma4/*/*_"$RUN"/model_"$STOP".pt >/dev/null 2>&1; do sleep 20; kill -0 $PID 2>/dev/null || break; done
    sleep 10; kill $PID 2>/dev/null || true
  fi
  wait $PID || true
  ls "$(latest_run "$RUN")"/model_*.pt | tail -3
}

finish() {
  [ -n "${SKIP_FINISH:-}" ] && return 0
  local NAME=$1 CK=$2 SPEC=$3 FLAG=${4:-}
  [ "$FLAG" = rma9 ] && FLAG=--rma9 || FLAG=
  $PY scripts/suite_cand.py --phase1 "$CK" --name "$NAME" --spec "recipes/stages/$SPEC.json" --phase2_iters 300 --workers "$WORKERS" $FLAG
  echo "TorchScript policy: runs/$NAME/export/final.pt   (suite results: runs/$NAME/suite/results.json)"
}
