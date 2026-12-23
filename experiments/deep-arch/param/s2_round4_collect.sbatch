#!/usr/bin/env bash
# Round 4 data part on one exclusive param_iuac CPU node (the garuda/round4_collect.pbs job
# without udocker): the old-data split + clean + pack of the round-3 folders, then the chain's
# collection plan (C4 / S2-1 / S2-6 cohorts, one plan line after another), then split + clean +
# pack of each cohort: `python -m deep.jobs.round4_chain --data-only` (no training). Workers =
# the node's cores minus 2. The collection stops 30 min before the walltime; resubmit with the
# same OUT to resume (finished steps are skipped).
#   SRC=.../robot_deep_r4c OUT=.../robot_runs/s2_round4_data_<date> COLLECT_PLAN=... \
#   OLD_DIRS_FILE=.../s2_mass_fix_20261129/dirs.txt ROUND3_SPLIT=.../out_v2/split.json \
#   ROUND3_LABEL_FIX=.../out_v2/mass_fix.json [PY=...] [NEVER_HELDOUT=dark_c787840] \
#     sbatch param/s2_round4_collect.sbatch
# The data-only chain reads no training value, so ROUND4_VALUES defaults to {} (the C2 floors
# and the event weight are set later, at training: user 1 Dec, collect without a floor).
#SBATCH --job-name=robot_s2_round4_collect
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=cpu
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=2-00:00:00
#SBATCH --output=%x_%j.out
set -uo pipefail
: "${SRC:?}" "${OUT:?}" "${COLLECT_PLAN:?}" "${OLD_DIRS_FILE:?}" "${ROUND3_SPLIT:?}"
: "${ROUND3_LABEL_FIX:?}"
SRC="$(realpath -e "$SRC")" || exit 2
PY="${PY:-$SRC/.venv/bin/python}"
CORES="${SLURM_CPUS_ON_NODE:-$(nproc)}"
WORKERS=$((CORES - 2))
# Time left from squeue %L ("D-HH:MM:SS", "HH:MM:SS" or "MM:SS"), in seconds.
seconds_left() {
    local left days=0 hours=0 minutes seconds
    left=$(squeue -h -j "$SLURM_JOB_ID" -o %L)
    [[ "$left" == *-* ]] && { days=${left%%-*}; left=${left#*-}; }
    IFS=: read -ra parts <<< "$left"
    (( ${#parts[@]} == 3 )) && { hours=${parts[0]}; parts=("${parts[@]:1}"); }
    minutes=${parts[0]}; seconds=${parts[1]}
    echo $(( ((10#$days * 24 + 10#$hours) * 60 + 10#$minutes) * 60 + 10#$seconds ))
}
LIMIT_S=$(seconds_left)
END_S=$(($(date +%s) + LIMIT_S))
cd "$SRC" || exit 2
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export MUJOCO_GL="${MUJOCO_GL:-glfw}" XFARM_GL="${XFARM_GL:-glfw}"
"$PY" -c "import torch, mujoco, numpy, scipy" || { echo "venv import failed"; exit 2; }
mkdir -p "$OUT"
mapfile -t OLD_DIRS < <(grep -v '^[[:space:]]*$' "$OLD_DIRS_FILE")
read -ra never_heldout <<< "${NEVER_HELDOUT:-dark_c787840}"
CHAIN=(--out "$OUT" --gait-family "${GAIT_FAMILY:-$SRC/deep/data/gait_family.json}"
    --round4-values "${ROUND4_VALUES:-{\}}" --old-dirs "${OLD_DIRS[@]}"
    --walltime-end-s "$END_S" --data-only --source-split "$ROUND3_SPLIT"
    --old-label-fix "$ROUND3_LABEL_FIX" --never-heldout "${never_heldout[@]}"
    --controlled-collection --collect-plan "$COLLECT_PLAN" --collect-workers "$WORKERS")
{
    echo "time $(date -u +%FT%TZ) host $(hostname) cores $CORES workers $WORKERS end_s $END_S"
    echo "commit $(cat COMMIT 2>/dev/null)"
    printf '%q ' "$PY" -m deep.jobs.round4_chain "${CHAIN[@]}"
    echo
} >> "$OUT/launch.txt"
cp "$COLLECT_PLAN" "$OUT/" 2>/dev/null
"$PY" -m deep.jobs.round4_chain "${CHAIN[@]}"
rc=$?
echo "end $(date +%T) rc $rc"
exit $rc
