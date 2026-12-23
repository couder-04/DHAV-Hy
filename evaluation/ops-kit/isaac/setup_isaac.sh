#!/usr/bin/env bash
# Run ON THE VAST.AI INSTANCE (as root, inside tmux) after mac_push_vast.sh copied ~/xterra over.
#   tmux new -s setup
#   bash ~/xterra/ops_kit/isaac/setup_isaac.sh
#
# Installs Isaac Sim (pip) + Isaac Lab (source, for its tools) in a Python 3.11 venv at ~/isaac-env,
# converts the DHAV-1W URDF to USD and runs a headless smoke test of the submission in PhysX.
# 20-40 min the first time (Isaac Sim downloads ~15 GB of extensions and shader caches).
#
# Pinned to the stable pair Isaac Sim 5.1.0 + Isaac Lab v2.3.2 (Python 3.11, torch 2.7.0 cu128), whose APIs
# isaac_play.py is written against. Isaac Lab 3.0 / Isaac Sim 6.0 (Python 3.12) changed APIs; override only on purpose:
#   ISAACSIM_VER=... ISAACLAB_TAG=... bash setup_isaac.sh
set -euo pipefail
ISAACSIM_VER="${ISAACSIM_VER:-5.1.0}"
ISAACLAB_TAG="${ISAACLAB_TAG:-v2.3.2}"
XT="$HOME/xterra"
ENV="$HOME/isaac-env"
export OMNI_KIT_ACCEPT_EULA=YES
say() { printf '\n\033[1;32m[isaac-setup]\033[0m %s\n' "$*"; }

say "GPU check"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || { echo "no NVIDIA GPU visible"; exit 1; }
if nvidia-smi --query-gpu=name --format=csv,noheader | grep -qiE "A100|H100|H200|B200|GB200|V100"; then
  echo "WARNING: this GPU has no RT cores. Headless physics works; rendering, video and streaming will not." >&2
fi
ldd --version | head -1     # Isaac Sim pip wheels need GLIBC >= 2.35 (Ubuntu 22.04+)

say "system packages"
export DEBIAN_FRONTEND=noninteractive
SUDO=""; [ "$(id -u)" = 0 ] || SUDO=sudo
$SUDO apt-get update -y
$SUDO apt-get install -y --no-install-recommends git tmux rsync curl ca-certificates ffmpeg build-essential cmake \
  libglu1-mesa libgl1 libegl1 libxt6 libxrandr2 libxinerama1 libxcursor1 libxi6 libsm6 libice6 libxkbcommon0 \
  libvulkan1 vulkan-tools >/dev/null

say "python 3.11 venv (uv)"
if ! command -v uv >/dev/null 2>&1; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$PATH"
[ -d "$ENV" ] || uv venv --python 3.11 --seed "$ENV"
# vast.ai's "(main)" prompt is a conda env at /venv/main. isaaclab.sh reads CONDA_PREFIX
# before VIRTUAL_ENV, so a later `source ~/isaac-env/bin/activate` is not enough:
# ./isaaclab.sh -p still runs /venv/main/bin/python, which does not have isaaclab.
# This file is what every later shell sources, including the rest of this script.
cat > "$HOME/.isaac_env" <<EOF
# source this in every shell:  . ~/.isaac_env
export OMNI_KIT_ACCEPT_EULA=YES
export PATH="\$HOME/.local/bin:\$PATH"
if [ -f /opt/miniforge3/etc/profile.d/conda.sh ]; then
  # shellcheck disable=SC1091
  . /opt/miniforge3/etc/profile.d/conda.sh
fi
if command -v conda >/dev/null 2>&1; then
  _n=0
  while [ -n "\${CONDA_PREFIX:-}" ] && [ "\$_n" -lt 3 ]; do
    _n=\$((_n + 1))
    conda deactivate || break
  done
  unset _n
fi
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_PYTHON_EXE
# shellcheck disable=SC1091
. "$ENV/bin/activate"
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PROMPT_MODIFIER CONDA_PYTHON_EXE
export XT=$XT
export ISAACLAB="\$HOME/IsaacLab"
EOF
# shellcheck disable=SC1090
. "$HOME/.isaac_env"
grep -q isaac_env "$HOME/.bashrc" || echo '[ -f ~/.isaac_env ] && . ~/.isaac_env' >> "$HOME/.bashrc"
say "python: $(command -v python)   CONDA_PREFIX=${CONDA_PREFIX:-unset}"
if [ -n "${CONDA_PREFIX:-}" ] || [ "$(command -v python)" != "$ENV/bin/python" ]; then
  echo "[isaac-setup] expected $ENV/bin/python with CONDA_PREFIX unset" >&2
  exit 1
fi
python -m pip install --upgrade pip

say "Isaac Sim $ISAACSIM_VER (pip)"
python -m pip install "isaacsim[all,extscache]==$ISAACSIM_VER" --extra-index-url https://pypi.nvidia.com
# no -U: that flag upgrades numpy out of isaacsim-kernel's pin (numpy==1.26.0)
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128

say "Isaac Lab $ISAACLAB_TAG (source)"
[ -d "$HOME/IsaacLab" ] || git clone --depth 1 --branch "$ISAACLAB_TAG" https://github.com/isaac-sim/IsaacLab.git "$HOME/IsaacLab"
cd "$HOME/IsaacLab"
# isaaclab.sh --install runs each extension via `find -exec`. find exits 0 even when
# that pip fails, which is how the script reached the import check with no isaaclab
# package installed. Install the core package with this venv's pip so a failure stops here.
# The rsl_rl extra is not used for TorchScript playback, and current tensordict requires torch>=2.11.
# Pin Isaac Sim's runtime deps first: Lab requires numpy<2, and numpy 2.x is already in this env.
python -m pip install \
  "numpy==1.26.0" "pillow==11.3.0" "psutil==5.9.8" \
  "typing_extensions==4.12.2" "websockets==12.0"
# mujoco 4.x pulls mujoco-studio, which requires websockets>=13 and breaks isaacsim-kernel
# (websockets==12.0). 3.10.0 is the public release this repo's sim2sim was written against.
python -m pip uninstall -y mujoco-studio mujoco-studio-wasm mujoco-core >/dev/null 2>&1 || true
python -m pip install "mujoco==3.10.0" pyyaml imageio imageio-ffmpeg
"$ENV/bin/python" -m pip install -e "source/isaaclab"
# Lab's dependency set can move these again. Isaac Sim 5.1 rejects anything else.
python -m pip install \
  "numpy==1.26.0" "pillow==11.3.0" "psutil==5.9.8" \
  "typing_extensions==4.12.2" "websockets==12.0"

say "confirm isaaclab imports from $ENV"
./isaaclab.sh -p -c "import isaaclab, isaaclab.app, numpy, os, sys; assert os.path.realpath(sys.prefix) == os.path.realpath('$ENV'), sys.prefix; assert numpy.__version__ == '1.26.0', numpy.__version__; print(isaaclab.__file__)"

say "smoke test: empty stage, headless (first launch builds caches: several minutes)"
smoke_log="$HOME/isaac_setup_smoke.log"
set +e
timeout 1800 ./isaaclab.sh -p scripts/tutorials/00_sim/create_empty.py --headless >"$smoke_log" 2>&1
smoke_rc=$?
set -e
tail -30 "$smoke_log" || true
if [ "$smoke_rc" -ne 0 ]; then
  echo "[isaac-setup] empty-stage smoke test failed (exit $smoke_rc). Full log: $smoke_log" >&2
  exit "$smoke_rc"
fi

say "URDF -> USD"
bash "$XT/ops_kit/isaac/convert_robot.sh"

if [ -f "$XT/dark/submission/final.pt" ]; then
  say "policy smoke test in PhysX: 6 s at 2 m/s on flat"
  timeout 1800 ./isaaclab.sh -p "$XT/ops_kit/isaac/isaac_play.py" --usd "$XT/usd/dhav1w.usd" \
    --policy "$XT/dark/submission/final.pt" --mjcf "$XT/dark/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml" \
    --cmd 2 0 0 --duration 6 --headless --out "$XT/isaac_runs/smoke.json" 2>&1 | grep -E "^\[isaac\]|Error|error" | tail -8 || true
fi
say "done. Next: bash ~/xterra/ops_kit/isaac/run_play.sh --help"
