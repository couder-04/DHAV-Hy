#!/usr/bin/env bash
# Sim2real drive GUI (profiles off / realistic / nominal / hard, tracks 0-12). Defaults to ../submission/final.pt.
set -euo pipefail
H="$(cd "$(dirname "$0")" && pwd)"
[ -f "$H/sim/local.env" ] || { echo "sim/local.env missing: copy sim/local.env.example and fill it in"; exit 1; }
set -a; source "$H/sim/local.env"; set +a
export PYTHONPATH="$H/sim:$H/bench:${PYTHONPATH:-}" S2R_RELEASE="$H"
PYTHONWARNINGS=ignore exec "$PY" "$H/bench/drive_gui_s2r.py" "$@"
