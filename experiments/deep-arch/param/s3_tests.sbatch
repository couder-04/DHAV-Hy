#!/usr/bin/env bash
# S3 tests on one param_iuac CPU node: pilot checks first, then the full run up to LAST_PRIORITY
# inside the same allocation. Account: param_iuac uses its default account (no -A).
#   X=/scratch/$USER/IITM15/robot
#   sbatch --export=ALL,SRC=$X/robot_s3_deep,POLICIES=$X/robot_s3_policies,\
#          POLICY_SOURCES=$X/robot_s3_inputs/policy_sources.txt,RUN_NAME=<name> param/s3_tests.sbatch
# POLICY_SOURCES: lines "<name> <directory>" for exports already on the cluster; each is copied into
# POLICIES/<name>.param next to the SOURCE.json shipped in POLICIES/sources/<name>.json (md5 checked
# by the job's preflight). Existing folders are never overwritten.
#SBATCH --job-name=robot_s3_tests
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=48
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
: "${SRC:?}" "${POLICIES:?}" "${POLICY_SOURCES:?}" "${RUN_NAME:?}"
X="${ROBOT_ROOT:-/scratch/$USER/IITM15/robot}"
SRC="$(cd "$SRC" && pwd)"
PY="${PY:-$X/robot_deep/.venv/bin/python}"
SCRIPTS="${SCRIPTS:-/scratch/$USER/pulsar_cluster/src/stack/scripts}"
OUT="${S3_OUT:-$X/robot_s3_runs/$RUN_NAME}"  # S3_OUT: another output folder (round 4 job)
read -ra S3_EXTRA <<< "${S3_FLAGS:-}"  # S3_FLAGS: harness flags (run_flags.py), both stages
JOB="$SLURM_JOB_ID"
NODE="$(hostname -s)"
WORKERS="${WORKERS:-$(( $(nproc) - 2 ))}"
SAFETY_S="${SAFETY_S:-1800}"
mkdir -p "$OUT/jobs/$JOB"
JOB_DIR="$OUT/jobs/$JOB"
cd "$SRC"
export PYTHONPATH="$SRC" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=glfw XFARM_GL=glfw  # PARAM CPU nodes have no EGL/OSMesa
echo "$(date +%T) node $NODE, workers $WORKERS, job $JOB, code $(cat COMMIT 2>/dev/null)"

# Policies: copy each cluster export once, next to its shipped SOURCE.json; never overwrite.
while read -r name directory; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    destination="$POLICIES/$name.param"
    if [[ ! -e "$destination" ]]; then
        # Copy only the files the GitHub export holds (cluster folders carry extras such as
        # COMMIT); the preflight then checks every md5 against the shipped SOURCE.json.
        "$PY" - "$POLICIES/sources/$name.json" "$directory" "$destination.partial" <<'PY'
import json
import shutil
import sys
from pathlib import Path

source_path, directory, destination = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
destination.mkdir(parents=True)
for relative_path in json.loads(source_path.read_text())["md5"]:
    (destination / relative_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(directory / relative_path, destination / relative_path)
shutil.copy2(source_path, destination / "SOURCE.json")
PY
        mv "$destination.partial" "$destination"
    fi
done < "$POLICY_SOURCES"

# Hash of the synced tree, including uncommitted and new files.
find deep -type f \( -name '*.py' -o -name '*.json' \) -print0 | sort -z | xargs -0 sha256sum |
    sha256sum | cut -d ' ' -f 1 > "$JOB_DIR/CODE_HASH"
echo "$NODE" > "$JOB_DIR/nodes"
end_s=$(( $(date +%s) + $(squeue -h -j "$JOB" -o %L | awk -F'[-:]' '
    NF == 4 {print $1*86400+$2*3600+$3*60+$4}
    NF == 3 {print $1*3600+$2*60+$3}
    NF == 2 {print $1*60+$2}') ))

run_s3() {
    local out=$1
    shift
    "$PY" -m deep.jobs.s3_tests --scripts "$SCRIPTS" --policies-dir "$POLICIES" \
        --manifest "${MANIFEST:-deep/s3/policies.json}" --code-hash-file "$JOB_DIR/CODE_HASH" \
        --out "$out" --nodes-file "$JOB_DIR/nodes" --node "$NODE" --job-tag "$JOB" \
        --workers "$WORKERS" --seed "${S3_SEED:-313}" --sensor-noise "${SENSOR_NOISE:-envsuite}" \
        ${S3_EXTRA[@]+"${S3_EXTRA[@]}"} "$@"
}

echo "$(date +%T) pilot"
# A pilot "fails" whenever a policy falls (expected for job B / C runs), so only exceptions or a
# zero rate stop the job (as garuda/s3_job_c.pbs). PILOT_WALL_S sets the pilot's episode guard
# (5 x the value); the old default of 10 s stays unless it is set.
run_s3 "$OUT/pilot" --pilot --budget-hours 1 --started-at-s "$(date +%s)" \
    --expected-wall-s "${PILOT_WALL_S:-10}" || echo "$(date +%T) pilot status failed; checking for exceptions"
"$PY" -c "import json, sys; r = json.load(open(sys.argv[1])); \
sys.exit(0 if r['exceptions'] == 0 and r['episodes_per_minute'] > 0 else \
f'pilot: {r[\"exceptions\"]} exceptions, {r[\"episodes_per_minute\"]} episodes/min')" \
    "$OUT/pilot/pilot_report.json"
expected_wall_s=$("$PY" - "$OUT/pilot/pilot_report.json" "$WORKERS" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1]))
print(60 * int(sys.argv[2]) / report["episodes_per_minute"])
PY
)
budget_hours=$("$PY" -c "print(max(0.1, ($end_s - $(date +%s) - $SAFETY_S) / 3600))")
echo "$(date +%T) full run: budget ${budget_hours} h, expected ${expected_wall_s} s per episode"
run_s3 "$OUT/full" --budget-hours "$budget_hours" --started-at-s "$(date +%s)" \
    --expected-wall-s "$expected_wall_s" --last-priority "${LAST_PRIORITY:-5}"
echo "$(date +%T) done"
