#!/usr/bin/env bash
# Set SRC, DIRS_FILE, GAIT_FAMILY, OUT and HELDOUT before submitting.
# COLLECT_SCRIPTS overrides the organiser scripts path from cluster.env.
#SBATCH --job-name=pulsar_s2_mass_fix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
set -o noclobber

log() { printf '%s %s\n' "$(date +%T)" "$*"; }

log "env check"
: "${SRC:?}" "${DIRS_FILE:?}" "${GAIT_FAMILY:?}" "${OUT:?}" "${HELDOUT:?}"
SRC="$(realpath -e "$SRC")"
DIRS_FILE="$(realpath -e "$DIRS_FILE")"
GAIT_FAMILY="$(realpath -e "$GAIT_FAMILY")"
PY="${PY:-$SRC/.venv/bin/python}"
WORKERS="${WORKERS:-40}"
mkdir -p "$OUT"
OUT="$(realpath -e "$OUT")"
export SRC DIRS_FILE GAIT_FAMILY OUT HELDOUT WORKERS
if [[ -z "${COLLECT_SCRIPTS:-}" ]]; then
    root="${PULSAR_ROOT:-/scratch/$USER/pulsar_cluster}"
    source "${PULSAR_CLUSTER_CONF:-$HOME/.config/pulsar/cluster.env}"
    COLLECT_SCRIPTS="$root/src/stack/$(dirname "$PULSAR_EVAL_SCRIPT")"
fi
COLLECT_SCRIPTS="$(realpath -e "$COLLECT_SCRIPTS")"
cd "$SRC"
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export MUJOCO_GL="${MUJOCO_GL:-glfw}" XFARM_GL="${XFARM_GL:-glfw}"

outputs=(scene_mass.json mass_fix.json split.json pack)
if [[ "${RUN_CLEAN:-1}" != 0 ]]; then
    outputs+=(checks.json)
fi
for output in "${outputs[@]}"; do
    if [[ -e "$OUT/$output" || -L "$OUT/$output" ]]; then
        log "output already exists: $OUT/$output" >&2
        exit 1
    fi
done
"$PY" -c 'import mujoco, numpy, scipy; from deep.data import cleaning, pack, split'

log "mass scene check"
scene_temp="$(mktemp "$OUT/.scene_mass.XXXXXX")"
trap 'rm -f -- "$scene_temp"' EXIT
# The scene check is a report item only: a failure is logged and the data steps still run.
if "$PY" -m deep.data.cleaning.mass_scene_check --scripts "$COLLECT_SCRIPTS" >| "$scene_temp"; then
    ln -T -- "$scene_temp" "$OUT/scene_mass.json"
else
    log "mass scene check FAILED (see above); continuing with the data steps"
fi

log "build mass fix"
"$PY" -m deep.data.cleaning.mass_fix --dirs-file "$DIRS_FILE" --workers "$WORKERS" \
    --out "$OUT/mass_fix.json"

log "split"
"$PY" -m deep.data.split --dirs-file "$DIRS_FILE" --drop-list "$OUT/mass_fix.json" \
    --heldout "$HELDOUT" --out "$OUT/split.json"

log "pack"
"$PY" -m deep.data.pack --dirs-file "$DIRS_FILE" --split "$OUT/split.json" \
    --label-fix "$OUT/mass_fix.json" --out "$OUT/pack"

if [[ "${RUN_CLEAN:-1}" != 0 ]]; then
    log "clean"
    "$PY" -m deep.data.clean --dirs-file "$DIRS_FILE" --split "$OUT/split.json" \
        --label-fix "$OUT/mass_fix.json" --out "$OUT/checks.json"
fi
if [[ -n "${AFTER_CMD:-}" ]]; then
    log "after command"
    bash -c "$AFTER_CMD"
fi
log "mass fix complete"
printf 'OUT=%q\nPACK=%q\nSPLIT=%q\nMASS_FIX=%q\n' \
    "$OUT" "$OUT/pack" "$OUT/split.json" "$OUT/mass_fix.json"
