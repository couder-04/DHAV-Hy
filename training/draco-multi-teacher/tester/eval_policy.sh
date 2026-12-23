#!/usr/bin/env bash
# ==============================================================================
# Fast Benchmark Suite Evaluator (Suite v1.2.1)
# ==============================================================================

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

POLICY_PATH="${1:-${ROOT_DIR}/release/canonical_1500_gate_pass/policy.jit.pt}"
DEPLOY_PATH="${2:-${ROOT_DIR}/release/canonical_1500_gate_pass/deploy.yaml}"
OUT_DIR="${3:-${ROOT_DIR}/results/eval_latest}"
SCENARIOS="${4:-dash_standing,stress_friction,stress_slope,stress_push}"
ASSETS_DIR="${5:-${ROOT_DIR}/train/xterra_loco/mjlab/assets/dhav1w}"

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "=============================================================================="
echo " Evaluating Policy on Benchmark Suite v1.2.1"
echo " Policy    : ${POLICY_PATH}"
echo " Deploy    : ${DEPLOY_PATH}"
echo " Scenarios : ${SCENARIOS}"
echo " Output    : ${OUT_DIR}"
echo "=============================================================================="

mkdir -p "${OUT_DIR}"

${PYTHON_BIN} -m envsuite run \
    --policy "${POLICY_PATH}" \
    --deploy "${DEPLOY_PATH}" \
    --assets-dir "${ASSETS_DIR}" \
    --scenarios "${SCENARIOS}" \
    --episodes 3 \
    --workers 3 \
    --no-video --plots none \
    --out "${OUT_DIR}"

echo "=============================================================================="
echo " Checking Gate Verification..."
echo "=============================================================================="

${PYTHON_BIN} "${SCRIPT_DIR}/check_gate.py" "${OUT_DIR}/results.json"
