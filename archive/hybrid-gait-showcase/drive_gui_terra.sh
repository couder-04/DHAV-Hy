#!/usr/bin/env bash
# Soft-terrain (terramechanics) drive GUI launcher (tracks 0-12 + 13 soft turf, 14 wet grass, 15 dry sand, 16 mud, 17 mixed).
# Profiles: off / realistic / nominal / hard. Needs sim/local.env.
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
[ -f "$H/sim/local.env" ] || { echo "sim/local.env missing: copy sim/local.env.example to sim/local.env"; exit 1; }
set -a; source "$H/sim/local.env"; set +a
export PYTHONPATH="$H/sim:$H/scripts/terra:${PYTHONPATH:-}" S2R_RELEASE="$H"
PYTHONWARNINGS=ignore exec "$PY" "$H/scripts/terra/drive_gui_s2r.py" "$@"
