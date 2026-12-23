#!/usr/bin/env bash
# S3 job C on a vast CPU box (preset cpu_s3): pilot first, then the full run in the time left
# before END_S minus SAFETY_S, as param/s3_tests.sbatch but without Slurm. Workers = cores - 2.
# Writes to $RESULTS/s3_job_c.
# Required: POLICIES (folder of <name>.param exports with SOURCE.json), SCRIPTS (organisers'
#           scripts folder)
# Optional: S3_FLAGS (default "--preset job_c_2026_11_30", the D109 job C preset in
#           deep/jobs/s3_tests/presets.py), OUT MANIFEST S3_SEED SENSOR_NOISE LAST_PRIORITY
#           SAFETY_S WORKERS
source "$(dirname "$0")/common.sh"
: "${POLICIES:?}" "${SCRIPTS:?}"
S3_FLAGS="${S3_FLAGS:---preset job_c_2026_11_30}"
OUT="${OUT:-$RESULTS/s3_job_c}"
WORKERS="${WORKERS:-$(( $(nproc) - 2 ))}"
SAFETY_S="${SAFETY_S:-1800}"
read -ra S3_EXTRA <<< "$S3_FLAGS"
export MUJOCO_GL="${MUJOCO_GL:-egl}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
TAG="vast_$(date +%s)"
JOB_DIR="$OUT/jobs/$TAG"
log_revision "$JOB_DIR" "WORKERS=$WORKERS" "S3_FLAGS=$S3_FLAGS" "SAFETY_S=$SAFETY_S"
cd "$REPO" || exit 1
find deep -type f \( -name '*.py' -o -name '*.json' \) -print0 | sort -z | xargs -0 sha256sum |
    sha256sum | cut -d ' ' -f 1 > "$JOB_DIR/CODE_HASH"
hostname -s > "$JOB_DIR/nodes"

run_s3() {
    local out=$1
    shift
    run "$PY" -m deep.jobs.s3_tests --scripts "$SCRIPTS" --policies-dir "$POLICIES" \
        --manifest "${MANIFEST:-deep/s3/policies.json}" --code-hash-file "$JOB_DIR/CODE_HASH" \
        --out "$out" --nodes-file "$JOB_DIR/nodes" --node "$(hostname -s)" --job-tag "$TAG" \
        --workers "$WORKERS" --seed "${S3_SEED:-313}" --sensor-noise "${SENSOR_NOISE:-envsuite}" \
        "${S3_EXTRA[@]}" "$@"
}

run_s3 "$OUT/pilot" --pilot --budget-hours 1 --started-at-s "$(date +%s)" || exit 1
if [ "$DRY_RUN" = "1" ]; then
    expected_wall_s=60
else
    expected_wall_s=$("$PY" -c "import json, sys; r = json.load(open(sys.argv[1])); \
print(60 * int(sys.argv[2]) / r['episodes_per_minute'])" "$OUT/pilot/pilot_report.json" "$WORKERS")
fi
budget_hours=$("$PY" -c "print(max(0.1, ($(seconds_left) - $SAFETY_S) / 3600))")
echo "full run: budget ${budget_hours} h, expected ${expected_wall_s} s per episode"
run_s3 "$OUT/full" --budget-hours "$budget_hours" --started-at-s "$(date +%s)" \
    --expected-wall-s "$expected_wall_s" --last-priority "${LAST_PRIORITY:-5}"
