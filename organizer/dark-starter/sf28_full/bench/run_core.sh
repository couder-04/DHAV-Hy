#!/usr/bin/env bash
# run_core.sh ARGS... : instrumented drive world used by the stair battery, headless (--test), settings from ../sim/local.env
H="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$H/.." && pwd)"
set -a; source "$R/sim/local.env"; set +a
export PYTHONPATH="$R/sim:${PYTHONPATH:-}" OMP_NUM_THREADS=1
cd "$R"; PYTHONWARNINGS=ignore exec nice -n 10 "$PY" "$H/world_gate_core.py" --js none --test "$@"
