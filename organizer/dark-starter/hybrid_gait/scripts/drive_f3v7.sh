#!/usr/bin/env bash
# Live driving of the F3v7 submission file in the organisers' physics.
#   ./drive_f3v7.sh                         drive runs/t19/submit/F3v7/final.pt, full stick = 7.0 (declared max)
#   ./drive_f3v7.sh --flat                  no obstacles
#   ./drive_f3v7.sh other/final.pt          another exported policy (needs deploy.yaml and agent.yaml next to it)
# DARK_ORG_RESET=0 turns off the per-run policy reset (the organisers' own scripts do not reset).
cd "$(dirname "$0")"
source local.env
POL=runs/t19/submit/F3v7/final.pt
if [ -n "${1:-}" ] && [ "${1#-}" = "$1" ]; then POL="$1"; shift; fi
export DARK_ORG_RESET="${DARK_ORG_RESET:-1}"
PYTHONPATH=. PYTHONUNBUFFERED=1 exec "$PY" -m copykit.drive --policy "$POL" --vmax 7.0 "$@"
