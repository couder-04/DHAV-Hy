"""Put the training stack on a server, inside ~/IITM15/xterra/tools. No sudo; nothing outside that folder."""
from pathlib import Path

SOURCES = ("dark", "environments", "xfarm")
SKIP = (".git", "__pycache__", ".venv", "*.pyc", ".DS_Store", "runs", "logs", "secrets", "config/xfarm.yaml",
        "config/param.yaml", "ship", "wandb", ".pytest_cache", "*.egg-info", "out.mp4", "*.tgz")

SCRIPT = r"""
set -e
T="$HOME/{root}/tools"; B="$T/mamba/envs/tools/bin"
export PATH="$B:$PATH" UV_CACHE_DIR="$T/uv-cache" UV_PYTHON_INSTALL_DIR="$T/python" TMPDIR="$T/tmp"
mkdir -p "$T/tmp" "$T/envs"
# A real git of our own: a `git` already on a server's PATH may not be real.
[ -x "$B/git" ] || MAMBA_ROOT_PREFIX="$T/mamba" "$T/bin/micromamba" install -y -q -n tools -c conda-forge git >/dev/null
"$B/git" --version
uv venv -q --allow-existing --python 3.12 "$T/envs/train"
PY="$T/envs/train/bin/python"
# The CUDA 12.6 build is the newest that works on every server: 12.8 fails in cuDNN on Rudra's driver and on
# H100 MIG slices, and newer builds do not load at all. Pin it, or the next install takes the newest from PyPI.
uv pip uninstall -q --python "$PY" torch 2>/dev/null || true     # an installed build would otherwise be kept
uv pip install -q --python "$PY" torch --index-url https://download.pytorch.org/whl/cu126
V=$("$PY" -c "import torch; print(torch.__version__)")
uv pip install -q --python "$PY" --no-sources --index https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match \
    "torch==$V" "$T/src/environments[onnx,torch]" "$T/src/dark" "$T/src/xfarm[train]" \
    mujoco==3.10.0 mujoco-warp==3.10.0.3 warp-lang==1.15.0 pygame matplotlib
uv cache prune -q
rm -rf "$T/tmp"
"$PY" -c "import torch, mujoco, mjlab, xterra_loco, envsuite, xfarm; print('ok torch', torch.__version__, 'mujoco', mujoco.__version__, 'envsuite', envsuite.__version__)"
du -sh "$T" | cut -f1
"""


CODE_ONLY = r"""
set -e
T="$HOME/{root}/tools"; B="$T/mamba/envs/tools/bin"
export PATH="$B:$PATH" UV_CACHE_DIR="$T/uv-cache" UV_PYTHON_INSTALL_DIR="$T/python" TMPDIR="$T/tmp"
mkdir -p "$T/tmp"
uv pip install -q --python "$T/envs/train/bin/python" --no-sources --no-deps --reinstall "$T/src/environments" "$T/src/dark" "$T/src/xfarm"
rm -rf "$T/tmp"
"$T/envs/train/bin/python" -c "import envsuite.farms as F; print('ok farms', F.list_farms())"
"""


def install(srv, transport, repo: Path, code_only: bool = False):
    """Copy the sources, then install. `code_only` skips packages, for when only the team's code changed."""
    workspace = repo.parent
    for name in SOURCES:
        transport.sh(f'mkdir -p "$HOME/{srv["root"]}/tools/src/{name}"')
        transport.upload(workspace / name, f'{srv["root"]}/tools/src/{name}', excludes=SKIP)
    return transport.sh((CODE_ONLY if code_only else SCRIPT).format(root=srv["root"]), timeout=2400)
