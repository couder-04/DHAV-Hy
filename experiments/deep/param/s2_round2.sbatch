#!/usr/bin/env bash
# S2 round 2 on ONE param_iuac GPU node (brief_s2_round2.md B, B2, B3): smoke stage (speed and packing per base),
# then 99 runs (78 switch runs + 21 controls) in one shared queue over both A100s, the round 3 collection on the
# spare cores, the fill queue on spare room, and the standard report tables. Resubmit with the same OUT to resume.
#   export SRC=$X/pulsar_deep PACK=... SPLIT=... OUT=... [COLLECT_OUT=... COLLECT_DRIVERS=a,b,...]
#   sbatch --export=ALL [--reservation=iitp] [--nodelist=rpgpu009] param/s2_round2.sbatch
# Optional environment: SMOKE_ONLY=1, RUNS (comma list), FILL_ITEMS, RAM_CEILING (default 0.85), COLLECT_EPISODES
# (0 = until training ends), PATCH_CHANGES, COLLECT_SCRIPTS, COLLECT_ROOT, REFERENCE_DIR, MAX_RUNS_PER_GPU.
# Lists are built inside the job or exported before sbatch: --export=ALL,DATA=a,b cuts at the first comma.
#SBATCH --job-name=pulsar_s2_round2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
# --exclusive: the whole node, all CPU cores; --mem=0: PARAM nodes register no memory size
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=4-00:00:00
# walltime trap: TERM to this script 15 min before the end
#SBATCH --signal=B:TERM@900
#SBATCH --output=%x_%j.out
set -uo pipefail
: "${SRC:?}" "${PACK:?}" "${SPLIT:?}" "${OUT:?}"
SRC="$(cd "$SRC" && pwd)" || exit 1
PY="${PY:-$SRC/.venv/bin/python}"
cd "$SRC" || exit 1
mkdir -p "$OUT" || exit 1
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export MUJOCO_GL=glfw XFARM_GL=glfw          # PARAM nodes have no EGL/OSMesa (collection)
echo "$(date +%T) node $(hostname), cores $(nproc), job $SLURM_JOB_ID, code $(cat "$SRC/COMMIT" 2>/dev/null), out $OUT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || { echo "nvidia-smi failed"; exit 1; }
"$PY" -c "import torch, sys; print(torch.__version__, 'cuda', torch.cuda.device_count()); sys.exit(torch.cuda.device_count() < 2)" \
    || { echo "python env check failed"; exit 1; }
END_S=$(( $(date +%s) + $(squeue -h -j "$SLURM_JOB_ID" -o %L | awk -F'[-:]' '{ if (NF==4) print ($1*86400+$2*3600+$3*60+$4); else if (NF==3) print ($1*3600+$2*60+$3); else print ($1*60+$2) }') ))

ARGS=(--pack "$PACK" --split "$SPLIT" --out "$OUT" --devices cuda:0,cuda:1 --walltime-end-s "$END_S"
      --ram-ceiling "${RAM_CEILING:-0.85}" --max-runs-per-gpu "${MAX_RUNS_PER_GPU:-8}" --packing-rule "${PACKING_RULE:-throughput}")
[[ -n "${SMOKE_ONLY:-}" ]] && ARGS+=(--smoke-only)
[[ -n "${RUNS:-}" ]] && ARGS+=(--runs "$RUNS")
[[ -n "${FILL_ITEMS+x}" ]] && ARGS+=(--fill-items "$FILL_ITEMS")
[[ -n "${COLLECT_ROOT:-}" ]] && ARGS+=(--collect-root "$COLLECT_ROOT")
[[ -n "${REFERENCE_DIR:-}" ]] && ARGS+=(--reference-dir "$REFERENCE_DIR")
[[ -n "${PATCH_CHANGES:-}" ]] && ARGS+=(--patch-changes "$PATCH_CHANGES")

# Round 3 collection: only when every input is there (MuJoCo in the venv, scripts, every driver folder).
COLLECT_OK=1
for name in ${COLLECT_DRIVERS//,/ }; do [[ -d "$name" ]] || { echo "collection: driver missing: $name"; COLLECT_OK=0; }; done
[[ -n "${COLLECT_DRIVERS:-}" && -n "${COLLECT_OUT:-}" && -d "${COLLECT_SCRIPTS:-/nonexistent}" ]] || COLLECT_OK=0
if [[ -n "${COLLECT_DRIVERS:-}" ]] && ! "$PY" -c "import mujoco" 2>/dev/null; then
    # offline from our own uv cache (PyPI is not reachable on param); the pinned version of pyproject's extra
    X_ROOT="$(dirname "$SRC")"
    UV_CACHE_DIR="$X_ROOT/.uv-cache-pulsar" UV_PYTHON_INSTALL_DIR="$X_ROOT/.uv-python-pulsar" \
        "${UV:-$HOME/.local/bin/uv}" pip install --offline --python "$PY" "mujoco==3.10.0" || echo "mujoco install failed"
fi
"$PY" -c "import mujoco" 2>/dev/null || { echo "collection: mujoco not importable in $PY"; COLLECT_OK=0; }
if (( COLLECT_OK )); then
    ARGS+=(--collect-python "$PY" --collect-scripts "$COLLECT_SCRIPTS" --collect-drivers "$COLLECT_DRIVERS"
           --collect-out "$COLLECT_OUT" --collect-episodes "${COLLECT_EPISODES:-0}")
    echo "collection: on -> $COLLECT_OUT"
else
    echo "collection: SKIPPED (inputs missing, see above); training goes on"
fi

[[ -n "${PROBE_COUNTS:-}" ]] && ARGS+=(--probe-counts "$PROBE_COUNTS")
[[ -n "${REDO_SMOKE:-}" ]] && ARGS+=(--redo-smoke)

# NVIDIA MPS (MPS=1, default): the small kernels of the runs sharing a GPU run at the same time instead of
# taking turns. No admin rights needed on an exclusive node; the job runs without it if it fails to start.
if [[ "${MPS:-1}" == 1 ]]; then
    export CUDA_MPS_PIPE_DIRECTORY="/tmp/pulsar_mps_${SLURM_JOB_ID}/pipe" CUDA_MPS_LOG_DIRECTORY="$OUT/mps_${SLURM_JOB_ID}"
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    if nvidia-cuda-mps-control -d && sleep 2 && "$PY" -c "import torch; torch.zeros(1, device='cuda:1'); print('mps ok')"; then
        echo "MPS: on (pipe $CUDA_MPS_PIPE_DIRECTORY)"
        trap_mps() { echo quit | nvidia-cuda-mps-control; }
    else
        echo "MPS: failed to start, running without it"; echo quit | nvidia-cuda-mps-control 2>/dev/null
        unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
        trap_mps() { :; }
    fi
else
    trap_mps() { :; }
fi

"$PY" -m deep.jobs.round2 "${ARGS[@]}" &
pid=$!
trap 'echo "$(date +%T) signal: forwarding TERM"; kill -TERM "$pid" 2>/dev/null' TERM USR1
while true; do
    wait "$pid"; rc=$?
    kill -0 "$pid" 2>/dev/null || break
done
trap_mps
echo "$(date +%T) round 2 exit $rc; stages: $OUT/stages.jsonl; summary: $OUT/report/job_summary.json"
exit "$rc"
