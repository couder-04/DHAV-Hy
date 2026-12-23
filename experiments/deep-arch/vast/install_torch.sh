#!/usr/bin/env bash
# install_torch.sh <uv project dir>: after `uv sync`, swap in the torch build the GPU needs.
# TORCH_CUDA: "" = keep what the sync installed (the cu126 lock); cu126 / cu128 = that build;
# auto = cu128 on Blackwell (compute capability >= 12: RTX 5090, RTX 6000 Pro), else keep.
# The laptop / cu126 lock is never changed: this only touches the project's .venv on the box.
# Later `uv run` calls must pass --no-sync, or uv restores the locked build.
set -euo pipefail
PROJECT=$1
TORCH_CUDA="${TORCH_CUDA:-}"
TORCH_VERSION="${TORCH_VERSION:-2.13.0}"   # the torch pin of pyproject.toml / envs/s4
DRY_RUN="${DRY_RUN:-0}"
build=$TORCH_CUDA
if [ "$build" = "auto" ]; then
    capability=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)
    major=${capability%%.*}
    if [ -n "$major" ] && [ "$major" -ge 12 ]; then build=cu128; else build=""; fi
    echo "GPU compute capability ${capability:-none}: torch build ${build:-as locked}"
fi
if [ -z "$build" ]; then exit 0; fi
if [ "$build" = "cu126" ] && [ -f "$PROJECT/uv.lock" ]; then exit 0; fi   # the lock is cu126
command=(uv pip install --python "$PROJECT/.venv/bin/python" --reinstall-package torch
         "torch==$TORCH_VERSION" --index-url "https://download.pytorch.org/whl/$build")
echo "+ ${command[*]}"
if [ "$DRY_RUN" = "1" ]; then exit 0; fi
"${command[@]}"
"$PROJECT/.venv/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', \
torch.version.cuda, 'archs', torch.cuda.get_arch_list() if torch.cuda.is_available() else '-')"
