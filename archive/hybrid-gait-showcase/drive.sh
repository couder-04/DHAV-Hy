#!/usr/bin/env bash
# CLI drive launcher for the full release policy (live MuJoCo viewer or --test headless).
# Needs sim/local.env (copy sim/local.env.example to sim/local.env).
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
[ -f "$H/sim/local.env" ] || { echo "sim/local.env missing: copy sim/local.env.example to sim/local.env"; exit 1; }
set -a; source "$H/sim/local.env"; set +a
POL="$H/final/final.pt"
if [ -n "${1:-}" ] && [ "${1#-}" = "$1" ]; then POL="$1"; shift; fi
export PYTHONPATH="$H/sim:$H/scripts/bench:${PYTHONPATH:-}" OMP_NUM_THREADS=1
cd "$H"
PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore exec "$PY" "$H/scripts/bench/drive_world_s2r.py" --policy "$POL" --vx-max "${VMAX:-11.0}" "$@"
