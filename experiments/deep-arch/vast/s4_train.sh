#!/usr/bin/env bash
# ARMS_FILE lists one robot JSON config per GPU, each with its own seed and output directory.
source "$(dirname "$0")/common.sh"
: "${ARMS_FILE:?text file with one robot JSON config path per GPU}"
cd "$REPO" || exit 1
S4_PY="${S4_PY:-/var/tmp/pulsar_s4/venv/bin/python}"
GPU_COUNT=$(gpu_count)
mapfile -t arms < "$ARMS_FILE"
(( GPU_COUNT > 0 && ${#arms[@]} == GPU_COUNT )) || {
    echo "Provide one config per GPU" >&2; exit 2;
}
OUT="${OUT:-$RESULTS/s4_train}"
log_revision "$OUT" "ARMS_FILE=$ARMS_FILE" "STEPS=${STEPS:-all}"
args=()
if [[ -n "${STEPS:-}" ]]; then args+=(--steps "$STEPS"); fi

pids=()
for gpu in "${!arms[@]}"; do
    run timeout "$(seconds_left)" env CUDA_VISIBLE_DEVICES="$gpu" "$S4_PY" -m deep.s4.train \
        --config "${arms[$gpu]}" --device cuda:0 "${args[@]}" \
        > "$OUT/arm-$gpu.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
