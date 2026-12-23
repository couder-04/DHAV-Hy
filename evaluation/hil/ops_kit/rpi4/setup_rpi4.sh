#!/usr/bin/env bash
# One-time setup of a headless Raspberry Pi 4 (64-bit server OS) for xTerra MuJoCo sims.
# Run ON THE PI, after push_to_pi.sh has copied ~/xterra over:
#
#   bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh            # install + self-test
#   bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh --service  # also start the live viewer on boot (systemd)
#
# Works on Ubuntu Server 22.04/24.04 (arm64) and Raspberry Pi OS Lite 64-bit (Bookworm).
# What it does: apt packages (Python, Mesa offscreen GL, ffmpeg, mDNS), 2 GB swap if RAM < 6 GB,
# a venv at ~/xterra-venv with mujoco/torch/numpy/pyyaml/pillow/imageio/PyOpenGL, picks the
# working MuJoCo GL backend (egl on the VideoCore GPU, else osmesa software), and runs a smoke test.
set -euo pipefail
WANT_SERVICE=0
[ "${1:-}" = "--service" ] && WANT_SERVICE=1
XT="$HOME/xterra"
VENV="$HOME/xterra-venv"
say() { printf '\n\033[1;36m[setup]\033[0m %s\n' "$*"; }

arch="$(uname -m)"
if [ "$arch" != "aarch64" ]; then
  echo "This needs a 64-bit OS (uname -m = aarch64); found $arch. Re-flash with the 64-bit server image." >&2
  exit 1
fi
. /etc/os-release
say "OS: $PRETTY_NAME, $(nproc) cores, $(awk '/MemTotal/{printf "%.1f GB", $2/1048576}' /proc/meminfo) RAM"

say "apt packages"
sudo apt-get update -y
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y \
  python3 python3-venv python3-dev python3-pip build-essential git rsync tmux htop curl \
  avahi-daemon libosmesa6 libgl1 libegl1 libgles2 libglu1-mesa ffmpeg libopenblas0 || true
sudo systemctl enable --now avahi-daemon >/dev/null 2>&1 || true      # lets the Mac reach <hostname>.local

say "USB joystick support (joydev -> /dev/input/js0)"
if ! sudo modprobe joydev 2>/dev/null; then
  # Ubuntu's Pi kernel keeps joydev in the extra-modules package
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y "linux-modules-extra-$(uname -r)" >/dev/null 2>&1 || true
  sudo modprobe joydev 2>/dev/null || echo "  (joydev not available yet: reboot once, then plug the joystick in)"
fi
echo joydev | sudo tee /etc/modules-load.d/joydev.conf >/dev/null
sudo usermod -aG input "$USER"
ls /dev/input/js* 2>/dev/null && echo "  joystick found" || echo "  no joystick plugged in right now (that is fine)"

mem_kb=$(awk '/MemTotal/{print $2}' /proc/meminfo)
swap_kb=$(awk '/SwapTotal/{print $2}' /proc/meminfo)
if [ "$mem_kb" -lt 6000000 ] && [ "$swap_kb" -lt 1000000 ]; then
  say "adding a 2 GB swap file (torch + MuJoCo + several workers do not fit in ${mem_kb} kB otherwise)"
  if [ ! -f /swapfile ]; then
    sudo fallocate -l 2G /swapfile || sudo dd if=/dev/zero of=/swapfile bs=1M count=2048
    sudo chmod 600 /swapfile && sudo mkswap /swapfile
  fi
  sudo swapon /swapfile || true
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
fi

say "python venv at $VENV"
[ -d "$VENV" ] || python3 -m venv "$VENV"
"$VENV/bin/pip" install --upgrade pip wheel
"$VENV/bin/pip" install numpy pyyaml mujoco pillow imageio imageio-ffmpeg PyOpenGL
# Install the canonical CPU wheel (`+cpu`), NOT default PyPI `torch` on aarch64 (`+cu132`):
#   1) `+cu132` is ~17% faster at 1 thread than stock `+cpu` (optimistic timing bias vs real robot), and
#   2) `+cu132` crashes with SIGILL at `threads >= 2` (which is PyTorch's default on 4-core Pi 4 if the
#      organisers' deployment script does not explicitly call `torch.set_num_threads(1)`).
"$VENV/bin/pip" install --upgrade --force-reinstall torch --index-url https://download.pytorch.org/whl/cpu

say "choosing the MuJoCo offscreen backend"
GL=""
for b in egl osmesa; do
  if MUJOCO_GL=$b "$VENV/bin/python" - <<'EOF' >/dev/null 2>&1
import mujoco
m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><geom size=".1"/></worldbody></mujoco>')
r = mujoco.Renderer(m, 64, 64); d = mujoco.MjData(m); mujoco.mj_forward(m, d); r.update_scene(d); r.render()
EOF
  then GL=$b; break; fi
done
if [ -z "$GL" ]; then
  echo "[setup] WARNING: neither egl nor osmesa rendering works; sims still run headless, only video/live view is off" >&2
  GL=osmesa
fi
cat > "$HOME/.xterra_env" <<EOF
# sourced by the xterra scripts on this Pi
export MUJOCO_GL=$GL
export PYOPENGL_PLATFORM=$GL
export DARK_REPO=$XT/dark
export ORGM_WORK=$HOME/.cache/xterra_orgm
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PATH=$VENV/bin:\$PATH
EOF
grep -q xterra_env "$HOME/.bashrc" || echo '[ -f ~/.xterra_env ] && . ~/.xterra_env' >> "$HOME/.bashrc"
say "MuJoCo GL backend: $GL (written to ~/.xterra_env)"

# shellcheck disable=SC1091
. "$HOME/.xterra_env"
say "smoke test"
python - <<'EOF'
import mujoco, torch, numpy, yaml
print(f"  mujoco {mujoco.__version__}, torch {torch.__version__}, numpy {numpy.__version__}")
EOF
if [ -f "$XT/dark/submission/final.pt" ]; then
  python "$XT/ops_kit/rpi4/latency_check.py" "$XT/dark/submission/final.pt" || true
  say "2 s simulation of the submission (organisers' sim2sim)"
  python "$XT/ops_kit/bench/run_case.py" --dark "$XT/dark" --scene flat -- \
     --policy "$XT/dark/submission/final.pt" --cmd-vel 1 0 0 --duration 2 2>&1 | tail -3 || true
else
  echo "  (no $XT/dark/submission/final.pt yet: run push_to_pi.sh from the Mac, then re-run this script)"
fi

if [ "$WANT_SERVICE" = 1 ]; then
  say "installing the live viewer as a service (xterra-live, port 8080 on localhost)"
  sed -e "s#@USER@#$USER#g" -e "s#@HOME@#$HOME#g" "$XT/ops_kit/rpi4/xterra-live.service" \
    | sudo tee /etc/systemd/system/xterra-live.service >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl enable xterra-live
  sudo systemctl restart xterra-live            # restart so the service picks up the 'input' group
  systemctl --no-pager status xterra-live | head -5 || true
fi

t="$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null || echo 0)"
say "done. CPU temperature $((t/1000)) C (the Pi 4 throttles at 80 C: use a heatsink + fan for long runs)."
echo "  From the Mac:  ssh -L 8080:localhost:8080 xterra-pi   then open http://localhost:8080"
