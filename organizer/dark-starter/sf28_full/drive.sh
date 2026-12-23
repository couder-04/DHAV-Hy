#!/usr/bin/env bash
# CLI drive launcher (live MuJoCo viewer, or --test headless) for the submitted policy, with the sim2real layer.
# Usage:
#   ./drive.sh                                      live viewer, flat track, s2r off
#   ./drive.sh --track 5 --s2r realistic            temple stairs with the realistic sim2real profile
#   ./drive.sh --test --track 0 --test-cmd "1:11,0" --test-s 18 --js none
#   ./drive.sh path/to/other.pt [args]              drive another policy
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
[ -f "$H/sim/local.env" ] || { echo "sim/local.env missing: copy sim/local.env.example and fill it in"; exit 1; }
set -a; source "$H/sim/local.env"; set +a
POL="$H/../submission/final.pt"
if [ -n "${1:-}" ] && [ "${1#-}" = "$1" ]; then POL="$1"; shift; fi
export PYTHONPATH="$H/sim:$H/bench:${PYTHONPATH:-}" OMP_NUM_THREADS=1
cd "$H"
PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore exec "$PY" "$H/bench/drive_world_s2r.py" --policy "$POL" --vx-max "${VMAX:-11.0}" "$@"
