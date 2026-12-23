#!/usr/bin/env bash
# Run the S3 tests (task 9) on the spare cores of a running S2 round 3 GPU job, inside its allocation.
# Round 3 keeps priority: S3 runs at nice 19, one thread per worker, pinned to cores round 3 leaves free.
# The submitted round 3 batch script cannot change, so S3 joins as an overlapping job step; the step
# sees the round 3 SLURM_JOB_ID, and s3_tests.sbatch stops 30 min before that job's end.
#   JOBID=<round 3 job> CORES=14-39 WORKERS=24 bash param/s3_on_round3.sh   (keeps the srun client
#   in the foreground: start it inside screen on the login node; the work runs on the GPU node)
set -euo pipefail
: "${JOBID:?round 3 job id}" "${CORES:?cores for S3, e.g. 14-39}" "${WORKERS:?S3 worker count}"
X="${PULSAR_ROOT:-/scratch/$USER/TEAM/pulsar}"
ROUND3_OUT="${ROUND3_OUT:-$X/pulsar_runs/s2_round3_20261129/job}"
LOG="$ROUND3_OUT/s3_tests.log"
[[ -e "$LOG" ]] && { echo "$LOG exists: not overwritten (resume writes a new log name)"; exit 1; }
export SRC="$X/pulsar_s3_deep" POLICIES="$X/pulsar_s3_policies"
export POLICY_SOURCES="$X/pulsar_s3_inputs/policy_sources.txt" RUN_NAME="${RUN_NAME:-s3_c_envsuite}"
export SENSOR_NOISE=envsuite LAST_PRIORITY=5 WORKERS
exec srun --jobid="$JOBID" --overlap --ntasks=1 --cpu-bind=none --export=ALL \
    taskset -c "$CORES" nice -n 19 bash "$SRC/param/s3_tests.sbatch" > "$LOG" 2>&1
