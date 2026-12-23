#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$TASK_ROOT"
export PIP_CACHE_DIR="$TASK_ROOT/.install_cache/pip" TMPDIR="$TASK_ROOT/.install_cache/tmp"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
if [[ -e "$TASK_ROOT/.venv_recovery" ]]; then
  echo 'Environment already exists. Use it, or unpack into a new folder. Nothing changed.'
  exit 2
fi
"$PYTHON_BIN" -m venv "$TASK_ROOT/.venv_recovery"
PY="$TASK_ROOT/.venv_recovery/bin/python"
"$PY" -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
"$PY" -m pip install jax==0.12.0.1 jaxlib==0.12.0.1 jax-cuda12-plugin==0.12.0.1 jax-cuda12-pjrt==0.12.0.1 \
  mujoco==3.17.0 mujoco-mjx==3.17.0 numpy==2.5.4 PyYAML cma imageio imageio-ffmpeg pillow scipy matplotlib
echo "Environment ready: $PY"
echo 'Choose your permitted GPU with CUDA_VISIBLE_DEVICES, then follow START_HERE.md.'
