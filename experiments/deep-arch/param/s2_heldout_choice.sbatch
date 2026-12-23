#!/usr/bin/env bash
# Round 4 C4 / D109 Q9: the second held-out driver = the round-3 training driver with the fewest
# training episodes (first held-out and never-held-out drivers excluded). Rebuilds the round-3
# split from its own raw folders (--source-split checks they match), writes the new two-driver
# split, <stem>_heldout_choice.json and the per-driver training counts. Read-only on the data.
#   SRC=.../robot_deep_r4b DIRS_FILE=.../s2_mass_fix_20261129/dirs.txt \
#   SOURCE_SPLIT=.../s2_mass_fix_20261129/out_v2/split.json \
#   DROP_LIST=.../s2_mass_fix_20261129/out_v2/mass_fix.json OUT=.../new_folder \
#     [PY=...] [NEVER_HELDOUT=dark_c787840] sbatch param/s2_heldout_choice.sbatch
#SBATCH --job-name=robot_s2_heldout_choice
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
: "${SRC:?}" "${DIRS_FILE:?}" "${SOURCE_SPLIT:?}" "${DROP_LIST:?}" "${OUT:?}"
SRC="$(realpath -e "$SRC")"
PY="${PY:-$SRC/.venv/bin/python}"
mkdir -p "$OUT"
[[ ! -e "$OUT/split_r4.json" ]] || { echo "refusing to overwrite $OUT/split_r4.json"; exit 1; }
cd "$SRC"
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export GAIT_FAMILY="${GAIT_FAMILY:-$SRC/deep/data/gait_family.json}"
read -ra never_heldout <<< "${NEVER_HELDOUT:-dark_c787840}"
echo "$(date +%T) host $(hostname) commit $(cat COMMIT 2>/dev/null)"
"$PY" -m deep.data.split --dirs-file "$DIRS_FILE" --source-split "$SOURCE_SPLIT" \
    --drop-list "$DROP_LIST" \
    --second-heldout fewest-training --never-heldout "${never_heldout[@]}" --driver-counts \
    --out "$OUT/split_r4.json" | tee "$OUT/summary.json"
echo "$(date +%T) done"
