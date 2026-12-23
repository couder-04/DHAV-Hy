#!/usr/bin/env bash
# Round 4 data part on a vast CPU box (preset cpu_collect, 64-128 cores): the old-data split +
# pack, then COLLECT_PLAN (the chain's C4 / S2-1 / S2-6 cohorts) on every core, then split +
# clean + pack of each cohort. No training. Resumes with the same OUT. Writes to
# $RESULTS/collection; box A trains from these packs.
# Required: ROUND4_VALUES GAIT_FAMILY ROUND3_DATA COLLECT_PLAN
# Optional: OUT SPLIT (round-3 split, D53 exclusions) ROUND3_LABEL_FIX NEVER_HELDOUT
source "$(dirname "$0")/common.sh"
export OUT="${OUT:-$RESULTS/collection}"
export MUJOCO_GL="${MUJOCO_GL:-egl}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
log_revision "$OUT" "COLLECT_PLAN=${COLLECT_PLAN:-}" "ROUND3_DATA=${ROUND3_DATA:-}" \
    "MUJOCO_GL=$MUJOCO_GL"
if [ -n "${COLLECT_PLAN:-}" ] && [ -f "$COLLECT_PLAN" ]; then cp "$COLLECT_PLAN" "$OUT/"; fi
LAUNCH=("$PY" -m deep.jobs.vast.launch --data-only)
if [ "$DRY_RUN" = "1" ]; then LAUNCH+=(--dry); fi
"${LAUNCH[@]}"
