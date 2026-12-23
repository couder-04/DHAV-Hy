#!/usr/bin/env bash
# Runs INSIDE the Isaac Sim container on the instance, from /workspace/isaac_eval:   bash vast/on_instance_setup.sh
# Sanity checks, cache dirs and a headless smoke test. Stops at the first hard failure.
set -uo pipefail
cd "$(dirname "$0")/.."
PYI="${ISAACSIM_PYTHON:-/isaac-sim/python.sh}"                    # VERIFY ON INSTANCE: path of Isaac Sim's python in the image
echo "== 1. GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || { echo "no GPU visible (NVIDIA_DRIVER_CAPABILITIES?)"; exit 1; }
nvidia-smi -q | grep -i -E "Product Name|Product Architecture" | head -2
echo "(Isaac Sim rendering needs RT cores: RTX 4090/5090 are fine, A100/H100 are not.)"
echo "== 2. Isaac Sim python"
[ -x "$PYI" ] || { echo "$PYI not found; set ISAACSIM_PYTHON"; exit 1; }
"$PYI" -c "import sys; print(sys.version)" || exit 1
echo "== 3. cache directories (first start compiles shaders: several minutes, do not interrupt)"
mkdir -p /workspace/cache/ov /workspace/cache/kit /workspace/isaac_eval/results
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N
echo "== 4. python packages needed by the laptop-style checks (mujoco, pyyaml) inside Isaac's python"
"$PYI" -m pip install --quiet --no-input mujoco pyyaml 2>&1 | tail -2 || echo "pip install failed: the parity test's MuJoCo part will be skipped"
echo "== 5. config validation (pure Python)"
"$PYI" scripts/validate_configs.py || exit 1
echo "== 6. API probe (every Isaac symbol this project uses)"
"$PYI" scripts/api_probe.py || echo ">>> fix the MISSING items before continuing (see README troubleshooting)"
echo "== 7. ffmpeg"
command -v ffmpeg >/dev/null || echo "ffmpeg not found: recordings will be written as PNG frames (apt-get install -y ffmpeg if apt works)"
echo
echo "Setup finished. Next, in this order:"
echo "  $PYI scripts/convert_robot.py"
echo "  $PYI scripts/build_field.py"
echo "  $PYI scripts/obs_parity_test.py --bench-path /nonexistent --no-bench   # or push ../sim2real-bench and drop the flags"
echo "  $PYI scripts/isaac_rolling_test.py"
echo "  $PYI scripts/run_policy.py --backend isaac --smoke"
echo "  $PYI scripts/run_policy.py --backend isaac"
