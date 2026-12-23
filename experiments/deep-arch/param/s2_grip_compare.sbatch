#!/usr/bin/env bash
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=%x_%j.out
# Set --job-name=robot_grip_compare at submission.
set -euo pipefail
cd "${S4_REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
: "${PACK:?}" "${SPLIT:?}" "${RUN_DIR:?}" "${SAI_REPO:?}" "${OUTPUT:?}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
exec "${S2_PYTHON:-.venv/bin/python}" -m deep.standard_report.grip_compare \
    --pack "$PACK" --split "$SPLIT" --run-dir "$RUN_DIR" --sai-repo "$SAI_REPO" --output "$OUTPUT"
