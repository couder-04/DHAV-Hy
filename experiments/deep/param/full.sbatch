#!/usr/bin/env bash
# Stage 2 full collect, as a job array: one node per task, its own seed and output folder.
#   cd /scratch/$USER/pulsar_cluster/src/pulsar_design
#   sbatch -A iitp --array=0-3 --export=ALL,EPISODES=500 param/full.sbatch
#   16k plan (23 Nov): --array=0-15%4 --export=ALL,EPISODES=925,SEED_BASE=50000,CMD_MODE=<chosen>  (4 nodes at a time)
#   worlds (DECIDED 23 Nov): BUDGET=16 difficulty budget, DELAYS_ALWAYS=1 (defaults; BUDGET=0 DELAYS_ALWAYS=0 = old draw)
#SBATCH --job-name=s2_full
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=48
#SBATCH --mem=0                  # nodes register no memory size: never pass --mem=<size>
#SBATCH --time=08:00:00
#SBATCH --output=%x_%A_%a.out
set -euo pipefail
ROOT="${PULSAR_ROOT:-/scratch/$USER/pulsar_cluster}"
CONF="${PULSAR_CLUSTER_CONF:-$HOME/.config/pulsar/cluster.env}"
source "$CONF"                                     # PULSAR_EVAL_SCRIPT (relative to the stack)
SRC="${SRC:-$ROOT/src/pulsar_design}"
SRC="$(cd "$SRC" && pwd)" || exit 1                 # absolute, so paths survive cd
SCRIPTS="$ROOT/src/stack/$(dirname "$PULSAR_EVAL_SCRIPT")"
DRIVERS=$(python3 -c "import json;print(','.join('$ROOT/drivers/'+d['name'] for d in json.load(open('$SRC/deep/data/drivers.json'))['drivers']))")
EPISODES="${EPISODES:-500}"; TASK="${SLURM_ARRAY_TASK_ID:-0}"
OUT="$ROOT/runs/s2_full_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}/part${TASK}"
mkdir -p "$OUT"
cd "$SRC"
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MUJOCO_GL=glfw XFARM_GL=glfw          # PARAM CPU nodes have no EGL/OSMesa (cluster/eval.sbatch)
"$SRC/.venv/bin/python" -m deep.data.collect --scripts "$SCRIPTS" --drivers "$DRIVERS" --out "$OUT" \
    --episodes "$EPISODES" --workers "$(( EPISODES < SLURM_CPUS_PER_TASK ? EPISODES : SLURM_CPUS_PER_TASK ))" \
    --seed $(( ${SEED_BASE:-1000} + TASK )) --duration 12 --cmd-mode "${CMD_MODE:-driver}" \
    --budget "${BUDGET:-16}" $([ "${DELAYS_ALWAYS:-1}" = 1 ] && echo --delays-always) \
    --actuator "${ACTUATOR:-measured}" 2>&1 | tee "$OUT/collect.log"
echo "figures: $OUT/figures"
