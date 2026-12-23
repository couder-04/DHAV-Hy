#!/usr/bin/env bash
# Drive the superspeed composite live in the organisers' physics (MuJoCo viewer, gamepad or keyboard), in a world of
# six 100 m tracks: flat, slippery, rough, field course, obstacle course and temple stairs.
#   ./drive.sh                          the composite (fast + sprint + lateral + stair), full stick = 11 m/s, flat track
#   ./drive.sh --track 4                start on the obstacle course (0 flat ... 5 temple)
#   ./drive.sh policies/sprint/final.pt one of the parts on its own (deploy.yaml next to it)
#   VMAX=8 ./drive.sh                   lower top speed on the stick
#   ./drive.sh --js none                keyboard only (no gamepad); --js /dev/input/jsN for another pad
#   ./drive.sh --test --track 0 --test-vx 11 --test-s 30 --test-steer --js none   headless check, prints the result
# Needs sim/local.env (copy sim/local.env.example and fill in the paths).
set -euo pipefail
cd "$(dirname "$0")"
[ -f sim/local.env ] || { echo "sim/local.env missing: copy sim/local.env.example to sim/local.env and fill it in"; exit 1; }
set -a; source sim/local.env; set +a
POL=final/final.pt
if [ -n "${1:-}" ] && [ "${1#-}" = "$1" ]; then POL="$1"; shift; fi
export PYTHONPATH="$PWD/sim:${PYTHONPATH:-}"
PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore exec "$PY" scripts/drive_world.py --policy "$POL" --vx-max "${VMAX:-11.0}" "$@"
