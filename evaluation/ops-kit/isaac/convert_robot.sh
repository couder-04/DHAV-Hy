#!/usr/bin/env bash
# DHAV-1W URDF (dark/xterra_loco/mjlab/assets/dhav1w/urdf/dhav1w_rl.urdf) -> USD for Isaac Sim, on the instance.
# Joint drives are created with zero stiffness/damping: isaac_play.py computes every joint torque itself
# (PD + DC-motor torque-speed clip from deploy.yaml), exactly like the organisers' MuJoCo sim2sim.
set -euo pipefail
[ -f "$HOME/.isaac_env" ] && . "$HOME/.isaac_env"
XT="${XT:-$HOME/xterra}"
URDF="$XT/dark/xterra_loco/mjlab/assets/dhav1w/urdf/dhav1w_rl.urdf"
OUT="$XT/usd/dhav1w.usd"
mkdir -p "$(dirname "$OUT")"
cd "${ISAACLAB:-$HOME/IsaacLab}"
./isaaclab.sh -p scripts/tools/convert_urdf.py "$URDF" "$OUT" \
  --merge-joints --joint-target-type position --joint-stiffness 0.0 --joint-damping 0.0 --headless
ls -la "$OUT"
