#!/usr/bin/env bash
# S4 smoke throughput on a vast GPU box (preset box_b, also step 2 of probe.sh), the twin of
# param/s4_smoke_steps.sh without Slurm or offline wheels: the S4 venv is the separate uv
# project envs/s4 (mjlab 1.5.3, rsl-rl-lib 5.4.0; never the main .venv) synced from the
# internet, with the cu128 torch on Blackwell (install_torch.sh). Robot counts are spread over
# every GPU of the box, one process per count (each peak VRAM is its own); a failure (e.g. out
# of memory at 8k) is logged and the rest go on. Writes to $RESULTS/s4_smoke.
#
# Required (design values left open, D109: margin vs MULTICCD, contact buffers):
#   ROBOT_XML DEFAULT_JOINT_POSITIONS (16 comma-separated rad); optional SELF_CLEARANCE_MARGIN_M (default 0: MULTICCD on)
#   LEG_ACTION_BOUND CONTACTS_PER_ROBOT CONSTRAINTS_PER_ROBOT
# Optional: OUT ROBOT_COUNTS (default "1024 2048 4096 8192"), STEPS (200), WARMUP_STEPS (20),
#           COUNT_TIMEOUT_S (300 per count), TORCH_CUDA (auto)
source "$(dirname "$0")/common.sh"
: "${ROBOT_XML:?}" "${DEFAULT_JOINT_POSITIONS:?}"
: "${LEG_ACTION_BOUND:?}" "${CONTACTS_PER_ROBOT:?}" "${CONSTRAINTS_PER_ROBOT:?}"
OUT="${OUT:-$RESULTS/s4_smoke}"
ROBOT_COUNTS="${ROBOT_COUNTS:-1024 2048 4096 8192}"
STEPS="${STEPS:-200}"
WARMUP_STEPS="${WARMUP_STEPS:-20}"
COUNT_TIMEOUT_S="${COUNT_TIMEOUT_S:-300}"
S4_PROJECT="$REPO/envs/s4"
S4_PY="$S4_PROJECT/.venv/bin/python"
log_revision "$OUT" "ROBOT_COUNTS=$ROBOT_COUNTS" "STEPS=$STEPS" "WARMUP_STEPS=$WARMUP_STEPS" \
    "SELF_CLEARANCE_MARGIN_M=${SELF_CLEARANCE_MARGIN_M:-0}" "CONTACTS_PER_ROBOT=$CONTACTS_PER_ROBOT" \
    "CONSTRAINTS_PER_ROBOT=$CONSTRAINTS_PER_ROBOT" "TORCH_CUDA=${TORCH_CUDA:-auto}"
if [ ! -x "$S4_PY" ] || [ "${S4_RESYNC:-0}" = "1" ]; then
    run uv sync --project "$S4_PROJECT"
    run env TORCH_CUDA="${TORCH_CUDA:-auto}" DRY_RUN="$DRY_RUN" bash "$REPO/vast/install_torch.sh" \
        "$S4_PROJECT"
fi
if [ "$DRY_RUN" != "1" ]; then
    "$S4_PY" -c "import mjlab, mujoco, torch; print('mjlab ok; mujoco', mujoco.mj_versionString(), \
'torch', torch.__version__, 'cuda', torch.cuda.is_available())" | tee "$OUT/environment.txt"
fi
GPUS=$(gpu_count)
(( GPUS > 0 )) || { echo "no GPU on this box"; exit 1; }
read -ra COUNTS <<< "$ROBOT_COUNTS"

smoke_on_gpu() {   # smoke_on_gpu <gpu index>: the counts dealt to this GPU, one after another
    local gpu=$1 index
    for (( index = gpu; index < ${#COUNTS[@]}; index += GPUS )); do
        local count=${COUNTS[$index]}
        if run timeout "$COUNT_TIMEOUT_S" env CUDA_VISIBLE_DEVICES="$gpu" "$S4_PY" -m deep.s4.smoke \
            --robot-xml "$ROBOT_XML" --default-joint-positions "$DEFAULT_JOINT_POSITIONS" \
            --self-clearance-margin-m "${SELF_CLEARANCE_MARGIN_M:-0}" \
            --leg-action-bound "$LEG_ACTION_BOUND" --contacts-per-robot "$CONTACTS_PER_ROBOT" \
            --constraints-per-robot "$CONSTRAINTS_PER_ROBOT" --robot-count "$count" \
            --steps "$STEPS" --warmup-steps "$WARMUP_STEPS" --device cuda:0 \
            --output "$OUT/smoke_${count}.json"; then
            echo "robots $count on GPU $gpu: done"
        else
            echo "robots $count on GPU $gpu: FAILED or timed out"
        fi
    done
}

for (( gpu = 0; gpu < GPUS && gpu < ${#COUNTS[@]}; gpu++ )); do
    smoke_on_gpu "$gpu" > "$OUT/smoke_gpu${gpu}.log" 2>&1 &
done
wait
cat "$OUT"/smoke_gpu*.log
echo "results: $OUT"
