#!/usr/bin/env bash
# S2 screen on ONE param_iuac GPU node: both A100s, all CPU cores, everything in one job.
#   SRC="$PWD" PACK=/path/to/pack SPLIT=/path/to/split.json OUT=/path/to/output sbatch param/s2_screen.sbatch
# Optional environment: CONFIG, ARMS (comma-separated), SEEDS (default 3), UPDATES, PER_DEVICE (default 1).
# Account: param_iuac (CLUSTER_USER) uses its default account nsmext (-A iitp is invalid there); own PARAM uses -A iitp.
# Resume: submit again with the same OUT; finished runs are skipped.
# Python: PY (default $SRC/.venv/bin/python). A uv Python under /home did not start on compute nodes (20 Nov): use an
# env whose Python lives in /scratch, and test it in a 1-minute job first.
#SBATCH --job-name=pulsar_s2_screen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
# --exclusive: the whole node, all CPU cores
#SBATCH --exclusive
# --mem=0: PARAM nodes register no memory size, never pass --mem=<size>
#SBATCH --mem=0
#SBATCH --time=06:00:00
# walltime trap: TERM to this script 15 min before the end
#SBATCH --signal=B:TERM@900
#SBATCH --output=%x_%j.out
set -uo pipefail
: "${SRC:?}" "${PACK:?}" "${SPLIT:?}" "${OUT:?}"
SRC="$(cd "$SRC" && pwd)" || exit 1                 # absolute, so paths survive cd
PY="${PY:-$SRC/.venv/bin/python}"
SEEDS="${SEEDS:-3}"
PER_DEVICE="${PER_DEVICE:-1}"
cd "$SRC" || exit 1
mkdir -p "$OUT" || exit 1
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
echo "$(date +%T) node $(hostname), cores $(nproc), job $SLURM_JOB_ID, out $OUT"
GPUS="$(nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader)" || { echo "nvidia-smi check failed"; exit 1; }
echo "$GPUS"
if (( $(grep -c . <<< "$GPUS") < 2 )); then
    echo "expected both GPUs to be visible"
    exit 1
fi
"$PY" -c "import os, sys, torch; print(sys.version.split()[0], torch.__version__, 'cuda', torch.cuda.device_count(), 'affinity', len(os.sched_getaffinity(0))); sys.exit(torch.cuda.device_count() < 2)" || { echo "python env check failed"; exit 1; }

ARGS=(--pack "$PACK" --split "$SPLIT" --out "$OUT" --seeds "$SEEDS" --devices cuda:0,cuda:1 --per-device "$PER_DEVICE")
[[ -n "${CONFIG:-}" ]] && ARGS+=(--config "$CONFIG")
[[ -n "${ARMS:-}" ]] && ARGS+=(--arms "$ARMS")
[[ -n "${UPDATES:-}" ]] && ARGS+=(--updates "$UPDATES")
"$PY" -m deep.training.job.screen "${ARGS[@]}" &
pid=$!
# the walltime trap: forward TERM (and USR1) to the screen process
trap 'echo "$(date +%T) signal: forwarding TERM to the screen process"; kill -TERM "$pid" 2>/dev/null' TERM USR1
while true; do
    wait "$pid"; rc=$?                    # wait returns early when a trapped signal arrives: loop until it ends
    kill -0 "$pid" 2>/dev/null || break
done
echo "$(date +%T) deep.training.job.screen exit $rc; summary: $OUT/screen_summary.json"
exit "$rc"
