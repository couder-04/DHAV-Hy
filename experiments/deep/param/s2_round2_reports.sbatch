#!/usr/bin/env bash
# S2 round 2 reports on ONE param_iuac CPU node: the missing per-run tables (step 4 incl. stitched slices), then
# the job tables (runs.csv, head_gains.csv, pairwise / wins per switch vs its own base, long-run tables).
# No GPU and no collection: job 812964 starved its reports of CPU, so they run here alone.
#   export SRC=$X/pulsar_deep PACK=... SPLIT=... OUT=<round 2 job dir>
#   sbatch --export=ALL param/s2_round2_reports.sbatch
#SBATCH --job-name=pulsar_s2_round2_reports
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=cpu
#SBATCH --exclusive
# --mem=0: PARAM nodes register no memory size, never pass --mem=<size>
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.out
set -uo pipefail
: "${SRC:?}" "${PACK:?}" "${SPLIT:?}" "${OUT:?}"
SRC="$(cd "$SRC" && pwd)" || exit 1
PY="${PY:-$SRC/.venv/bin/python}"
cd "$SRC" || exit 1
export PYTHONPATH="$SRC${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
echo "$(date +%T) node $(hostname), cores $(nproc), job $SLURM_JOB_ID, code $(cat "$SRC/COMMIT" 2>/dev/null), out $OUT"
"$PY" -m deep.jobs.round2.report_job --pack "$PACK" --split "$SPLIT" --out "$OUT" --workers "${WORKERS:-16}"
rc=$?
echo "$(date +%T) reports exit $rc; summary: $OUT/report/report_job_summary.json"
exit "$rc"
