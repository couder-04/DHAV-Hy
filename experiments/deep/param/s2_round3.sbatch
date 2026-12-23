#!/usr/bin/env bash
# Run on one exclusive PARAM GPU node. Resubmit with the same OUT to resume.
# Account: param_iuac uses its default nsmext. On own PARAM use -A iitp.
#   export SRC=... PACK=... SPLIT=... OUT=... EXPECTED_COUNTS='{"train":...,"val_fit":...,"val_score":...,"val_heldout":...,"test":...}'
#   sbatch --export=ALL [--reservation=iitp] [--nodelist=rpgpu009] param/s2_round3.sbatch
#SBATCH --job-name=pulsar_s2_round3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --signal=B:TERM@900
#SBATCH --output=%x_%j.out
set -uo pipefail
: "${SRC:?}" "${PACK:?}" "${SPLIT:?}" "${OUT:?}" "${EXPECTED_COUNTS:?}"
SRC="$(cd "$SRC" && pwd)" || exit 1
PY="${PY:-$SRC/.venv/bin/python}"
cd "$SRC" || exit 1
mkdir -p "$OUT" || exit 1
OUT="$(cd "$OUT" && pwd)" || exit 1
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
echo "$(date +%T) node $(hostname), cores $(nproc), job $SLURM_JOB_ID, code $(cat "$SRC/COMMIT" 2>/dev/null), out $OUT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || exit 1
"$PY" -c "import torch, sys; print(torch.__version__, 'cuda', torch.cuda.device_count()); sys.exit(torch.cuda.device_count() < 2)" || exit 1
LEFT_S=$(squeue -h -j "$SLURM_JOB_ID" -o %L | awk -F'[-:]' '
    NF == 4 {print $1*86400+$2*3600+$3*60+$4}
    NF == 3 {print $1*3600+$2*60+$3}
    NF == 2 {print $1*60+$2}
')
[[ "$LEFT_S" =~ ^[0-9]+$ ]] || { echo "could not read remaining Slurm time"; exit 1; }
END_S=$(( $(date +%s) + LEFT_S ))
ARGS=(--pack "$PACK" --split "$SPLIT" --out "$OUT" --devices cuda:0,cuda:1
      --walltime-end-s "$END_S" --expected-counts "$EXPECTED_COUNTS")
[[ -n "${RUNS:-}" ]] && ARGS+=(--runs "$RUNS")
[[ -n "${CONFIG_OVERRIDES:-}" ]] && ARGS+=(--config-overrides "$CONFIG_OVERRIDES")

# MPS startup and pipe layout follow round 2. Round 3 requires MPS.
export CUDA_MPS_PIPE_DIRECTORY="/tmp/pulsar_mps_${SLURM_JOB_ID}/pipe" CUDA_MPS_LOG_DIRECTORY="$OUT/mps_${SLURM_JOB_ID}"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY" || exit 1
nvidia-cuda-mps-control -d || exit 1
trap 'echo quit | nvidia-cuda-mps-control' EXIT
sleep 2
"$PY" -c "import torch; torch.zeros(1, device='cuda:1'); print('mps ok')" || exit 1

"$PY" -m deep.jobs.round3 "${ARGS[@]}" &
pid=$!
trap 'echo "$(date +%T) signal: forwarding TERM"; kill -TERM "$pid" 2>/dev/null' TERM USR1
while true; do
    wait "$pid"; rc=$?
    kill -0 "$pid" 2>/dev/null || break
done
echo "$(date +%T) round 3 exit $rc; stages: $OUT/stages.jsonl; summary: $OUT/report_job_summary.json"
exit "$rc"
