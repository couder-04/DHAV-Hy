#!/usr/bin/env bash
# Stage 2 qualification smoke run: all 8 drivers, a few episodes each, on CPU (MuJoCo needs no GPU).
#   cd /scratch/$USER/pulsar_cluster/src/pulsar_design
#   sbatch -A iitp --export=ALL,EPISODES=24 param/smoke.sbatch
#SBATCH --job-name=s2_smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=48
#SBATCH --mem=0                  # nodes register no memory size: never pass --mem=<size>
#SBATCH --time=01:30:00
#SBATCH --output=%x_%j.out
set -euo pipefail
ROOT="${PULSAR_ROOT:-/scratch/$USER/pulsar_cluster}"
CONF="${PULSAR_CLUSTER_CONF:-$HOME/.config/pulsar/cluster.env}"
source "$CONF"                                     # PULSAR_EVAL_SCRIPT (relative to the stack)
SRC="${SRC:-$ROOT/src/pulsar_design}"
SRC="$(cd "$SRC" && pwd)" || exit 1                 # absolute, so paths survive cd
SCRIPTS="$ROOT/src/stack/$(dirname "$PULSAR_EVAL_SCRIPT")"
DRIVERS=$(python3 -c "import json;print(','.join('$ROOT/drivers/'+d['name'] for d in json.load(open('$SRC/deep/data/drivers.json'))['drivers']))")
EPISODES="${EPISODES:-24}"
OUT="$ROOT/runs/s2_smoke_${SLURM_JOB_ID}"
mkdir -p "$OUT"
cd "$SRC"
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MUJOCO_GL=glfw XFARM_GL=glfw          # PARAM CPU nodes have no EGL/OSMesa (cluster/eval.sbatch)
"$SRC/.venv/bin/python" -m deep.data.collect --scripts "$SCRIPTS" --drivers "$DRIVERS" --out "$OUT" \
    --episodes "$EPISODES" --workers "$(( EPISODES < SLURM_CPUS_PER_TASK ? EPISODES : SLURM_CPUS_PER_TASK ))" \
    --seed 0 --duration 12 2>&1 | tee "$OUT/collect.log"
echo "figures: $OUT/figures"
