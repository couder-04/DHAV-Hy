#!/usr/bin/env bash
# S4 smoke throughput (D109 item 4) on ONE PARAM GPU: build an offline S4 venv from a wheels
# folder, then time `python -m deep.s4.smoke` (mjlab scene -> reader -> state builder -> terms)
# for 1k, 2k, 4k and 8k robots, one process per count, and collect steps/s and VRAM as JSON.
# Submit with sbatch only (never run on a login node):
#   sbatch --export=ALL [--reservation=iitp] param/s4_smoke_steps.sh
#
# Required:  SRC (deep checkout), WHEELS (wheels folder, incl. mjlab 1.5.3, mujoco-warp, warp-lang
#            and a CUDA torch wheel), REQUIREMENTS (pinned list, e.g. req_param.txt),
#            ROBOT_XML (organisers' dhav1w.xml, read in place), DEFAULT_JOINT_POSITIONS (16 comma-
#            separated rad, from the deploy file), LEG_ACTION_BOUND; optional SELF_CLEARANCE_MARGIN_M (default 0: MULTICCD on)
# Optional:  ROBOT_COUNTS (default "1024 2048 4096 8192"), STEPS (200), WARMUP_STEPS (20),
#            SMOKE_DEVICES (default "cuda:0"; "cuda:0 cuda:1" = one lane per GPU),
#            CONTACTS_PER_ROBOT / CONSTRAINTS_PER_ROBOT (mjlab nconmax / njmax; default heuristic),
#            EXTRA_FIND_LINKS (a second wheels folder, e.g. for torch), TORCH_SITE (a site-packages
#            folder with an installed CUDA torch, used instead of a torch wheel), VENV (default
#            $SLURM_TMPDIR or /tmp + /pulsar_s4_venv), OUT (default $SRC/../runs/s4_smoke_<job id>)
#SBATCH --job-name=pulsar_s4_smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=0                  # nodes register no memory size: never pass --mem=<size>
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
: "${SRC:?}" "${WHEELS:?}" "${REQUIREMENTS:?}" "${ROBOT_XML:?}" "${DEFAULT_JOINT_POSITIONS:?}"
: "${LEG_ACTION_BOUND:?}"
SRC="$(cd "$SRC" && pwd)"
JOB_ID="${SLURM_JOB_ID:-local}"
ROBOT_COUNTS="${ROBOT_COUNTS:-1024 2048 4096 8192}"
STEPS="${STEPS:-200}"
WARMUP_STEPS="${WARMUP_STEPS:-20}"
VENV="${VENV:-${SLURM_TMPDIR:-/tmp}/pulsar_s4_venv_${JOB_ID}}"
# The round-4 chain passes its s4_smoke folder as $1 (its own OUT is the S2 run folder).
OUT="${1:-${OUT:-$SRC/../runs/s4_smoke_${JOB_ID}}}"
mkdir -p "$OUT"

# Offline venv: no index, wheels only (the compute nodes have no internet).
FIND_LINKS=(--find-links "$WHEELS")
if [[ -n "${EXTRA_FIND_LINKS:-}" ]]; then FIND_LINKS+=(--find-links "$EXTRA_FIND_LINKS"); fi
export UV_OFFLINE=1
uv venv --python "${S4_PYTHON:-3.12}" "$VENV"  # S4_PYTHON: an interpreter path when uv finds none
if [[ -n "${TORCH_SITE:-}" ]]; then
    # Reuse an installed CUDA torch (e.g. the S2 venv's site-packages, same torch pin) instead of
    # a ~3 GB torch wheel set: the pinned list goes in without dependency resolution (it is
    # complete apart from torch), and TORCH_SITE is appended last on sys.path, so every package
    # of this venv wins over the S2 venv's copies.
    uv pip install --python "$VENV/bin/python" --no-index --no-deps "${FIND_LINKS[@]}" \
        -r "$REQUIREMENTS"
    site=$("$VENV/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
    echo "$TORCH_SITE" > "$site/zz_torch_site.pth"
else
    uv pip install --python "$VENV/bin/python" --no-index "${FIND_LINKS[@]}" -r "$REQUIREMENTS" torch
fi
"$VENV/bin/python" -c "import mjlab, torch; print('mjlab ok; torch', torch.__version__, \
'cuda', torch.cuda.is_available())" | tee "$OUT/environment.txt"
git -C "$SRC" rev-parse HEAD >> "$OUT/environment.txt" 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.total --format=csv >> "$OUT/environment.txt" || true

cd "$SRC"
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
OPTIONAL=()
if [[ -n "${CONTACTS_PER_ROBOT:-}" ]]; then OPTIONAL+=(--contacts-per-robot "$CONTACTS_PER_ROBOT"); fi
if [[ -n "${CONSTRAINTS_PER_ROBOT:-}" ]]; then
    OPTIONAL+=(--constraints-per-robot "$CONSTRAINTS_PER_ROBOT")
fi
# SMOKE_DEVICES (default "cuda:0"): one lane per device, the counts dealt round-robin, so a
# smoke beside packed S2 runs spreads its memory traffic over both GPUs (user 1 Dec: memory
# bandwidth is the bottleneck). Within a lane the counts run one after another.
read -ra DEVICES <<< "${SMOKE_DEVICES:-cuda:0}"
run_lane() {
    local device=$1 count
    shift
    for count in "$@"; do
        # One process per count, so each peak VRAM is its own; a failure (e.g. out of memory)
        # is logged and the next count still runs.
        if "$VENV/bin/python" -m deep.s4.smoke --robot-xml "$ROBOT_XML" \
            --default-joint-positions "$DEFAULT_JOINT_POSITIONS" \
            --self-clearance-margin-m "${SELF_CLEARANCE_MARGIN_M:-0}" \
            --leg-action-bound "$LEG_ACTION_BOUND" --robot-count "$count" --steps "$STEPS" \
            --warmup-steps "$WARMUP_STEPS" --device "$device" "${OPTIONAL[@]}" \
            --output "$OUT/smoke_${count}.json" > "$OUT/smoke_${count}.log" 2>&1; then
            echo "robots $count on $device: done ($OUT/smoke_${count}.json)"
        else
            echo "robots $count on $device: FAILED (see $OUT/smoke_${count}.log)"
        fi
    done
}
read -ra COUNTS <<< "$ROBOT_COUNTS"
lane_pids=()
for (( lane = 0; lane < ${#DEVICES[@]}; lane++ )); do
    lane_counts=()
    for (( index = lane; index < ${#COUNTS[@]}; index += ${#DEVICES[@]} )); do
        lane_counts+=("${COUNTS[index]}")
    done
    (( ${#lane_counts[@]} )) || continue
    run_lane "${DEVICES[lane]}" "${lane_counts[@]}" &
    lane_pids+=($!)
done
wait "${lane_pids[@]}"
echo "results: $OUT"
