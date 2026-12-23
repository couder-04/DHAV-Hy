#!/usr/bin/env bash
# Stage 2 on ONE full GPU node: collect new worlds on the CPU cores while the GPUs train plan runs on the data so far.
# A small net uses < 1 GB of an 80 GB A100, so many runs share a GPU; MuJoCo runs on the CPU, so the cores collect.
# DATA holds commas, so export it in the shell (sbatch --export splits on commas):
#   export DATA=dir1,dir2,...; cd "$SRC"
#   sbatch -A <account> -J <name> --export=ALL,SRC=...,PLAN=...,FIRST=0,LAST=26[,COLLECT_EPISODES=1200] param/train.sbatch
# COLLECT_EPISODES=0 (default): train only. LAST=-1: collect only. New data lands in
#   $ROOT/runs/<DATA_PREFIX>s2_node_<job>/part0 and joins DATA from the next job on.
#SBATCH --job-name=s2_train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
: "${SRC:?}" "${PLAN:?}" "${DATA:?}"                 # code folder, plan folder, comma list of collect dirs
SRC="$(cd "$SRC" && pwd)" || exit 1                 # absolute, so paths survive cd
ROOT="${PULSAR_ROOT:-/scratch/$USER/pulsar_cluster}"
FIRST="${FIRST:-0}"; LAST="${LAST:-6}"
COLLECT_EPISODES="${COLLECT_EPISODES:-0}"; COLLECT_CPUS="${COLLECT_CPUS:-40}"
(( COLLECT_EPISODES > 0 )) || COLLECT_CPUS=0
N=$(( LAST - FIRST + 1 )); (( N < 1 )) && N=0
TRAIN_CPUS=$(( SLURM_CPUS_PER_TASK - COLLECT_CPUS ))
THREADS=$(( N > 0 ? TRAIN_CPUS / N : 1 )); (( THREADS < 1 )) && THREADS=1
PY="$SRC/.venv/bin/python"
cd "$SRC"
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$PLAN/runs"
export PYTHONUNBUFFERED=1
export S2_FEATURE_CACHE="${S2_FEATURE_CACHE:-$PLAN/feature_cache}"   # seeds of one config build features once
echo "data dirs: $(tr ',' '\n' <<< "$DATA" | wc -l); runs $FIRST..$LAST ($THREADS threads each); collect $COLLECT_EPISODES on $COLLECT_CPUS cores"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# collect: CPU MuJoCo on COLLECT_CPUS cores, from the start, in the background
cpid=""
if (( COLLECT_EPISODES > 0 )); then
    CONF="${PULSAR_CLUSTER_CONF:-$ROOT/cluster.env}"
    [[ -f "$CONF" ]] || CONF="$HOME/.config/pulsar/cluster.env"
    source "$CONF"                                   # PULSAR_EVAL_SCRIPT (relative to the stack)
    SCRIPTS="$ROOT/src/stack/$(dirname "$PULSAR_EVAL_SCRIPT")"
    DRIVERS=$(python3 -c "import json;print(','.join('$ROOT/drivers/'+d['name'] for d in json.load(open('$SRC/deep/data/drivers.json'))['drivers']))")
    COUT="$ROOT/runs/${DATA_PREFIX:-}s2_node_${SLURM_JOB_ID}/part0"
    mkdir -p "$COUT"
    echo "collect -> $COUT (seed ${COLLECT_SEED:-$SLURM_JOB_ID}, GL ${GL:-egl})"
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL="${GL:-egl}" XFARM_GL="${GL:-egl}" CUDA_VISIBLE_DEVICES= \
        "$PY" -m deep.data.collect --scripts "$SCRIPTS" --drivers "$DRIVERS" --out "$COUT" --episodes "$COLLECT_EPISODES" \
        --workers "$COLLECT_CPUS" --seed "${COLLECT_SEED:-$SLURM_JOB_ID}" --duration 12 > "$COUT/collect.log" 2>&1 &
    cpid=$!
fi

# NVIDIA MPS: without it the many runs on one GPU take turns; with it their small kernels run at the same time.
# One daemon per job, its pipe and log in node-local /tmp; if it cannot start, the runs share the GPU the plain way.
MPS=off
if (( N > 0 )) && [[ "${USE_MPS:-1}" == 1 ]] && command -v nvidia-cuda-mps-control >/dev/null; then
    export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps_pipe_${SLURM_JOB_ID}" CUDA_MPS_LOG_DIRECTORY="/tmp/mps_log_${SLURM_JOB_ID}"
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    if nvidia-cuda-mps-control -d; then
        MPS=on
        trap 'echo quit | nvidia-cuda-mps-control' EXIT
    else
        unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    fi
fi
echo "MPS $MPS"
USAGE="$PLAN/runs/node_usage_${SLURM_JOB_ID}.log"
( while true; do                                     # node use every minute: RAM, CPU load, per-GPU use and memory
    echo "$(date +%T) ram_used_gb=$(free -g | awk '/Mem:/{print $3}') load=$(cut -d' ' -f1 /proc/loadavg) mps=$MPS $(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | tr '\n' ' ')"
    sleep 60; done ) >> "$USAGE" &
mon=$!

# train: plan runs FIRST..LAST at once, round robin over the 2 GPUs
pids=()
MIN_FREE_GB="${MIN_FREE_GB:-25}"                     # RAM, not VRAM, limits how many runs fit at once
for (( i = FIRST; i <= LAST; i++ )); do
    (( i > FIRST )) && sleep 20                      # let the last run reach its memory peak first
    while (( $(free -g | awk '/Mem:/{print $7}') < MIN_FREE_GB )); do sleep 30; done
    gpu=$(( (i - FIRST) % 2 ))
    name=$(basename "$(ls "$PLAN"/*.json | sort | sed -n "$(( i + 1 ))p")" .json)
    echo "gpu $gpu -> run $i ($name)"
    OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS CUDA_VISIBLE_DEVICES=$gpu \
        "$PY" -m deep.training.experiments run --data "$DATA" --plan "$PLAN" --index "$i" --device cuda \
        > "$PLAN/runs/$name.stdout" 2>&1 &
    pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "$(date +%T) training done (fail=$fail)"
[[ -n "$cpid" ]] && { wait "$cpid" || fail=1; echo "$(date +%T) collect done: $(ls "$COUT"/part_*.npz 2>/dev/null | wc -l) worker files"; }
kill "$mon" 2>/dev/null || true
exit $fail
