#!/usr/bin/env bash
# Drive a policy live in the organisers' physics (MuJoCo viewer, gamepad or keyboard), in a world of six 100 m tracks:
# flat, slippery, rough, field course, obstacle course and temple stairs.
#   ./drive.sh                          the submission (fast + lateral + stair), full stick = 7.5 m/s, flat track
#   ./drive.sh --track 5                start on the temple stairs (0 flat ... 5 temple)
#   ./drive.sh policies/stair/final.pt  any other exported policy (deploy.yaml next to it)
#   VMAX=3 ./drive.sh                   lower top speed on the stick
#   ./drive.sh --js none                keyboard only (no gamepad); --js /dev/input/jsN for another pad
#   ./drive.sh --test --track 5 --test-vx 7.5 --test-s 200 --test-steer   headless check, prints the result
# Needs sim/local.env (copy sim/local.env.example and fill in the paths).
set -euo pipefail
cd "$(dirname "$0")"
[ -f sim/local.env ] || { echo "sim/local.env missing: copy sim/local.env.example to sim/local.env and fill it in"; exit 1; }
set -a; source sim/local.env; set +a
POL=submission/final.pt
if [ -n "${1:-}" ] && [ "${1#-}" = "$1" ]; then POL="$1"; shift; fi
export PYTHONPATH="$PWD/sim:${PYTHONPATH:-}"
PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore exec "$PY" scripts/drive_world.py --policy "$POL" --vx-max "${VMAX:-7.5}" "$@"
