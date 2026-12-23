#!/usr/bin/env bash
# Launcher window with a sim2real profile + seed (see README.md). Needs the release sim/local.env.
H="$(cd "$(dirname "$0")" && pwd)"; R="${S2R_RELEASE:-$(cd "$H/../../../release/superspeed" 2>/dev/null && pwd)}"
[ -f "$R/sim/local.env" ] || { echo "release sim/local.env missing"; exit 1; }
set -a; source "$R/sim/local.env"; set +a
export PYTHONPATH="$R/sim:${PYTHONPATH:-}" S2R_RELEASE="$R"
PYTHONWARNINGS=ignore exec "$PY" "$H/drive_gui_s2r.py" "$@"
