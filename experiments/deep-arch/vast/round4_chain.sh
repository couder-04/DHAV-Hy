#!/usr/bin/env bash
# S2 round 4 node chain on a vast GPU box (preset box_a: 4-8 x RTX 5090), the plain-launcher
# twin of param/s2_round4.sbatch COLLECT_FIRST=1: old-data split + pack, then the old-data
# round 4 training on every GPU (one run per GPU until a run has logged 300 updates, then the
# measured RAM / VRAM rule), round-3 re-scoring at nice 19 on GPU0 when RESCORE_RUNS is set.
# Every core of the box goes to the job unless COLLECT_CORES are set aside for a COLLECT_PLAN.
# Resumes: start it again with the same OUT. Writes to $RESULTS/round4_chain.
#
# Required: ROUND4_VALUES GAIT_FAMILY ROUND3_DATA (comma list of round-3 collect folders)
#           RUNS_PER_GPU (from the phase-0 probe)
# Optional: OUT PACK SPLIT RESCORE_RUNS (space list) RESCORE_PRIOR OLD_RUNS OLD_DATA_C3=1
#           CONFIG_OVERRIDES COLLECT_PLAN COLLECT_CORES NEVER_HELDOUT ROUND3_LABEL_FIX SPEED_PROBE
#           MPS=auto|on|off (default auto: on when nvidia-cuda-mps-control exists)
source "$(dirname "$0")/common.sh"
export OUT="${OUT:-$RESULTS/round4_chain}"
MPS="${MPS:-auto}"
log_revision "$OUT" "MPS=$MPS" "RUNS_PER_GPU=${RUNS_PER_GPU:-}" "OLD_RUNS=${OLD_RUNS:-}" \
    "ROUND4_VALUES=${ROUND4_VALUES:-}" "REFERENCE_UPDATES=${REFERENCE_UPDATES:-}" \
    "COLLECT_CORES=${COLLECT_CORES:-0}" "CONFIG_OVERRIDES=${CONFIG_OVERRIDES:-}"
if [ "$MPS" = "on" ] || { [ "$MPS" = "auto" ] && command -v nvidia-cuda-mps-control > /dev/null; }; then
    # Packed runs share each GPU under MPS as on param (round 3); off when the image lacks it.
    export CUDA_MPS_PIPE_DIRECTORY="/tmp/pulsar_mps/pipe" CUDA_MPS_LOG_DIRECTORY="$OUT/mps"
    run mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    run nvidia-cuda-mps-control -d || exit 1
    trap 'echo quit | nvidia-cuda-mps-control' EXIT
    echo "MPS: on"
else
    echo "MPS: off (packed runs share GPUs without MPS)"
fi
LAUNCH=("$PY" -m deep.jobs.vast.launch)
if [ "$DRY_RUN" = "1" ]; then LAUNCH+=(--dry); fi
"${LAUNCH[@]}"
