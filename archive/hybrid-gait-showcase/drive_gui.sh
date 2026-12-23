#!/usr/bin/env bash
# Sim2real drive GUI launcher (profiles: off / realistic / nominal / hard, tracks 0-12).
# Needs sim/local.env (copy sim/local.env.example to sim/local.env and fill in paths).
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
[ -f "$H/sim/local.env" ] || { echo "sim/local.env missing: copy sim/local.env.example to sim/local.env"; exit 1; }
set -a; source "$H/sim/local.env"; set +a
export PYTHONPATH="$H/sim:$H/scripts/bench:${PYTHONPATH:-}" S2R_RELEASE="$H"
PYTHONWARNINGS=ignore exec "$PY" "$H/scripts/bench/drive_gui_s2r.py" "$@"
