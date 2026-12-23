#!/usr/bin/env bash
# usage: run_sf.sh RUN_NAME WARM_CKPT [extra args]   (local settings from ../../sim/local.env)
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R="$(cd "$D/../.." && pwd)"
set -a; source "$R/sim/local.env"; set +a
RUN="$1"; WARM="$2"; shift 2
exec nice -n "${NICE:-5}" "$PY" "$D/train_sf.py" --run_name "$RUN" --warm_start "$WARM" "$@"
