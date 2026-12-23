#!/usr/bin/env bash
# Run ON THE MAC (macOS rsync or openrsync both work): copy what the Pi needs (~40 MB) into ~/xterra on the Pi. Safe to re-run; only changes move.
#
#   bash push_to_pi.sh                       # organisers' sim2sim + robot assets + current submission + ops_kit
#   bash push_to_pi.sh path/to/other.pt ...  # also copy extra policies (each with the deploy.yaml next to it)
#
# On the Pi they land as:
#   ~/xterra/dark/{scripts, xterra_loco/mjlab/assets/dhav1w, submission}
#   ~/xterra/ops_kit/
#   ~/xterra/policies/<parent-folder-name>/{final.pt, deploy.yaml}
set -euo pipefail
HOST="${PI_HOST:-xterra-pi}"
XT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"     # the xTerra folder on the Mac
D="$XT/dark"
RS=(rsync -az --exclude __pycache__ --exclude .DS_Store --exclude '*.pyc')

ssh "$HOST" 'mkdir -p ~/xterra/dark/xterra_loco/mjlab/assets ~/xterra/policies'
"${RS[@]}" "$D/scripts/" "$HOST:xterra/dark/scripts/"
"${RS[@]}" "$D/xterra_loco/mjlab/assets/dhav1w/" "$HOST:xterra/dark/xterra_loco/mjlab/assets/dhav1w/"
"${RS[@]}" --exclude final_weights.pt "$D/submission/" "$HOST:xterra/dark/submission/"
"${RS[@]}" --exclude runs/ "$XT/ops_kit/" "$HOST:xterra/ops_kit/"

for p in "$@"; do
  name="$(basename "$(dirname "$p")")"
  ssh "$HOST" "mkdir -p ~/xterra/policies/$name"
  "${RS[@]}" "$p" "$HOST:xterra/policies/$name/final.pt"
  [ -f "$(dirname "$p")/deploy.yaml" ] && "${RS[@]}" "$(dirname "$p")/deploy.yaml" "$HOST:xterra/policies/$name/deploy.yaml"
done
echo "[push] done. First time on the Pi:  ssh xterra-pi 'bash ~/xterra/ops_kit/rpi4/setup_rpi4.sh --service'"
