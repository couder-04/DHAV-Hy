#!/usr/bin/env bash
# run_world.sh ARGS... : sim2real drive world, headless (--test). Local simulator settings come from the release sim/local.env.
# Original (no sim2real layer) for comparison: ORIG=1 run_world.sh ... runs the instrumented world of the previous work folder.
H="$(cd "$(dirname "$0")" && pwd)"; P="$(cd "$H/../../.." && pwd)"; R="${S2R_RELEASE:-$P/release/superspeed}"
set -a; source "$R/sim/local.env"; set +a
export PYTHONPATH="$R/sim:${PYTHONPATH:-}" OMP_NUM_THREADS=1
cd "$R"
W="$H/drive_world_s2r.py"; [ -n "${ORIG:-}" ] && W="$P/work/rt10/world_gate_core.py"
PYTHONWARNINGS=ignore exec nice -n 10 "$PY" "$W" --js none --test "$@"
