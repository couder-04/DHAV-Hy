#!/usr/bin/env bash
# One-command benchmark run. Usage:  cd policy_pi_bench2 && bash run.sh
set -u
cd "$(dirname "$0")"
mkdir -p results
exec > >(tee results/run_log.txt) 2>&1

echo "== checks =="
ARCH=$(uname -m)
echo "arch: $ARCH"
if [ "$ARCH" != "aarch64" ]; then
  echo "ERROR: needs a 64-bit OS (uname -m must print aarch64). PyTorch has no 32-bit ARM build. Stop and report."
  exit 1
fi
python3 --version || { echo "ERROR: python3 missing. Stop and report."; exit 1; }
sha256sum -c SHA256SUMS || { echo "ERROR: file checksum mismatch. Stop and report."; exit 1; }

echo "== environment (local venv in ./.venv, nothing installed system-wide) =="
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv || { echo "ERROR: python3 -m venv failed. Install it with: sudo apt install -y python3-venv , then rerun."; exit 1; }
fi
.venv/bin/python -m pip install --upgrade pip >/dev/null
if ! .venv/bin/python -c "import torch, numpy" 2>/dev/null; then
  # CPU-only wheels from the PyTorch index. The default PyPI aarch64 wheel (CUDA build) crashed on a Pi 4 with
  # "Illegal instruction".
  .venv/bin/python -m pip install "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu \
    || .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu \
    || { echo "ERROR: could not install torch. Stop and report the error above."; exit 1; }
  .venv/bin/python -m pip install numpy || { echo "ERROR: could not install numpy. Stop and report."; exit 1; }
fi
.venv/bin/python -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__)"

echo "== benchmark (do not use the Pi for anything else until DONE is printed) =="
.venv/bin/python -I bench.py
