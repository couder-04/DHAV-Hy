#!/usr/bin/env bash
# run_world.sh ARGS... : sim2real drive world, headless (--test). Local simulator settings come from ../sim/local.env.
H="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$H/.." && pwd)"
set -a; source "$R/sim/local.env"; set +a
export PYTHONPATH="$R/sim:${PYTHONPATH:-}" OMP_NUM_THREADS=1
cd "$R"
PYTHONWARNINGS=ignore exec nice -n 10 "$PY" "$H/drive_world_s2r.py" --js none --test "$@"
