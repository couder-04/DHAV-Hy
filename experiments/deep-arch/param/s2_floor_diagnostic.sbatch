#!/usr/bin/env bash
# Q2 (D109): sigma-floor occupancy per Gaussian head on the saved round-3 predictions (no data,
# no forward pass): one CSV per run in $OUT, read-only on the round-3 runs. CPU only.
#   SRC=/path/to/deep RUNS_ROOT=.../s2_round3_20261129/job/runs OUT=/path/to/new/folder \
#     [RUN_GLOB='N?_s*'] [CHECKPOINT=checkpoint/best.pt] [SPLITS='val_score val_heldout'] \
#     sbatch param/s2_floor_diagnostic.sbatch
#SBATCH --job-name=pulsar_s2_floor
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
set -uo pipefail
: "${SRC:?}" "${RUNS_ROOT:?}" "${OUT:?}"
SRC="$(cd "$SRC" && pwd)" || exit 1
PY="${PY:-$SRC/.venv/bin/python}"
cd "$SRC" || exit 1
mkdir -p "$OUT" || exit 1
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
read -ra SPLIT_LIST <<< "${SPLITS:-val_score val_heldout}"
failed=0
for run_dir in "$RUNS_ROOT"/${RUN_GLOB:-N?_s*}; do
    [[ -d "$run_dir" ]] || continue
    name=$(basename "$run_dir")
    [[ -s "$OUT/$name.csv" ]] && { echo "$name: done"; continue; }
    echo "$(date +%T) $name"
    "$PY" -m deep.standard_report.floor_occupancy "$run_dir" --out "$OUT/$name.csv" \
        --checkpoint "${CHECKPOINT:-checkpoint/best.pt}" --splits "${SPLIT_LIST[@]}" \
        || { echo "$name failed"; failed=$((failed + 1)); }
done
echo "$(date +%T) done, $failed failed; tables in $OUT"
exit $(( failed > 0 ))
