#!/usr/bin/env bash
# Live driving of the F3v9_vkp_w09 sprint policy in the organisers' physics.
#   ./drive_f3v9.sh                         drive runs/T22_speed-limit/F3v9_vkp_w09/final.pt, full stick = 7.0 (declared max)
#   ./drive_f3v9.sh --flat                no obstacles
#   ./drive_f3v9.sh other/final.pt        another exported policy (needs deploy.yaml and agent.yaml next to it)
cd "$(dirname "$0")"
source local.env
POL=runs/T22_speed-limit/F3v9_vkp_w09/final.pt
if [ -n "${1:-}" ] && [ "${1#-}" = "$1" ]; then POL="$1"; shift; fi
export DARK_ORG_RESET="${DARK_ORG_RESET:-1}"
PYTHONPATH=. PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore exec "$PY" -m copykit.drive --policy "$POL" --vmax 7.0 "$@"
