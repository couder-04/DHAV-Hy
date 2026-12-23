#!/usr/bin/env bash
# Runs the single-network training on whichever GPU the runner chose. Everything worth keeping goes under $XTERRA_OUT.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="$PWD/.venv/bin/python"
export PYTHONNOUSERSITE=1
# the robot model comes from the server's own install, not from this bundle
mkdir -p xterra_loco/mjlab/assets
# a real copy, not a link: the code finds the robot with Path.glob("**/xmls/*.xml"), which does not follow symlinks in Python 3.12
[[ -e xterra_loco/mjlab/assets/dhav1w ]] || cp -a "${DHAV_ASSETS_DIR:?DHAV_ASSETS_DIR not set}" xterra_loco/mjlab/assets/dhav1w
export ROBOT_ROOT="$PWD"
echo "GPU: $(nvidia-smi -L 2>&1 | head -2 | tr '\n' ' ')  visible: ${CUDA_VISIBLE_DEVICES:-all}"
"$PY" -c "import torch, jax; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| jax', jax.__version__, jax.devices())"
ITERS="${ITERS:-5000}"; BUDGET_H="${BUDGET_H:-7}"; ENVS="${ENVS:-16384}"
export SKIP_FARM="${SKIP_FARM:-1}"          # the farm score takes most of an hour; run it later on final.pt
OUT="${XTERRA_OUT:?XTERRA_OUT not set}/run${ITERS}"
run_it() { "$PY" -u sprint/pipeline/run_final.py --go --checkpoint "$CK" --envs "$1" --iterations "$ITERS" --hours "$BUDGET_H" --seed "${SEED:-11}" --workers 16 --episodes "${EPISODES:-8}" --out "$2"; }
# ---- v2: continue job 1103 ----
# Its training checkpoints (model_*.pt, with the critic) are not copied back by the runner but stay in its folder on the server.
RESUME_JOB="${RESUME_JOB:-xterra_1103}"
OLD="$(cd "$XTERRA_OUT/../.." 2>/dev/null && pwd)/$RESUME_JOB/out/run5000/e8192/stage1"
CK=""
if [ -d "$OLD" ]; then
  last=$(ls -1 "$OLD"/model_*.pt 2>/dev/null | sed 's#.*/model_##; s#\.pt$##' | sort -n | tail -1)
  [ -n "$last" ] && CK="$OLD/model_$last.pt"
fi
WARMUP=40
if [ -z "$CK" ]; then
  echo "no training checkpoint of $RESUME_JOB reachable at $OLD; building one from its exported policy"
  CK="$PWD/sprint/pipeline/resume_assets/warm_from_policy.pt"
  "$PY" sprint/pipeline/make_warm.py sprint/pipeline/resume_assets/policy_1103_stage1_2125.pt sprint/pipeline/recovery_assets/d2m_model_1500.pt "$CK"
  WARMUP=120
fi
echo "resume checkpoint: $CK  (critic warm-up $WARMUP updates)"
export STAGES="${STAGES:-1:2000,2:4000}" CRITIC_WARMUP="${CRITIC_WARMUP:-$WARMUP}" PLAN=v2
T0=$(date +%s)
if ! run_it "$ENVS" "$OUT/e$ENVS"; then
  if (( $(date +%s) - T0 < 1200 )) && (( ENVS > 8192 )); then
    echo "early failure at $ENVS robots; retrying with 8192"
    run_it 8192 "$OUT/e8192"
  else
    exit 1
  fi
fi
echo "finished; look for report.txt under $OUT"
