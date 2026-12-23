#!/usr/bin/env bash
# ==============================================================================
# Master DAgger Training Script: 10,000 Iterations with 16,384 Parallel Bots
# Optimized for NVIDIA H100 (80GB VRAM) / High-Throughput Tensor Simulation
# ==============================================================================

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

PYTHON_BIN="${PYTHON_BIN:-python3}"
OUT_DIR="${1:-logs/draco_10k_h100}"
ITERS="${2:-10000}"
NUM_ENVS="${3:-16384}"

echo "=============================================================================="
echo " Starting Master DAgger Distillation on ${NUM_ENVS} Parallel Bots (${ITERS} iters)"
echo " Output Directory : ${OUT_DIR}"
echo " Python Binary    : ${PYTHON_BIN}"
echo "=============================================================================="

mkdir -p "${OUT_DIR}"

${PYTHON_BIN} scripts/distill_master.py \
    --teacher steer=mlp:teachers/draco_x_control_best/final.pt \
    --teacher traction=mlp:teachers/draco_teacher_race_long/final.pt \
    --teacher curb=jit:teachers/him_s3_mirror/final.pt \
    --teacher skate=mlp:teachers/draco_master_1500_optimized/final.pt \
    --teacher baseline=mlp:teachers/draco_master_1500_optimized/final.pt \
    --init baseline \
    --iters "${ITERS}" \
    --steps 12 \
    --epochs 2 \
    --beta_frac 0.15 \
    --c_sym 0.50 \
    --c_smooth 0.08 \
    --num_envs "${NUM_ENVS}" \
    --lr 3e-4 \
    --out "${OUT_DIR}"

echo "=============================================================================="
echo " Training finished. Exporting smooth gate-compliant policy..."
echo "=============================================================================="

${PYTHON_BIN} -c "
import sys; sys.path.insert(0, '.')
from scripts.export_smooth_policy import build_smooth_policy
build_smooth_policy(
    checkpoint_path='${OUT_DIR}/student_final.pt',
    output_path='${OUT_DIR}/policy.jit.pt',
    target_ground_speed_mps=2.94,
    slip_factor=0.94,
    max_accel_mps2=1.35,
)
print('[OK] Successfully compiled ${OUT_DIR}/policy.jit.pt')
"

echo "Done. Deployment artifact saved to: ${OUT_DIR}/policy.jit.pt"
