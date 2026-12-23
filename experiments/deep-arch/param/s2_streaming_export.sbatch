#!/usr/bin/env bash
# RUN_DIR=... OUTPUT=... sbatch --job-name=robot_s2_export param/s2_streaming_export.sbatch
# Set SRC to the source checkout if it differs from the submission directory.
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --output=%x_%j.out
set -euo pipefail

: "${RUN_DIR:?Set RUN_DIR to the S2 run directory}"
: "${OUTPUT:?Set OUTPUT to the TorchScript output file}"
RUN_DIR="$(realpath -e "$RUN_DIR")"
OUTPUT="$(realpath -m "$OUTPUT")"
SRC="${SRC:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$SRC"
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec "${PY:-.venv/bin/python}" -m deep.s2.streaming_export \
    --run-dir "$RUN_DIR" --output "$OUTPUT" --device cpu
