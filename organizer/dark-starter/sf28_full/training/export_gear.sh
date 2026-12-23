#!/usr/bin/env bash
# export_gear.sh CKPT OUT_DIR : training checkpoint -> mirror-averaged TorchScript component (final.pt + deploy.yaml)
#   e.g. ./export_gear.sh checkpoints/L23_299.pt ../components/mid_L23   reproduces the shipped component exactly
set -euo pipefail
T="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$T/.." && pwd)"
set -a; source "$R/sim/local.env"; set +a
CK="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; O="$(mkdir -p "$2" && cd "$2" && pwd)"; RAW="$O.raw"
( cd "$T/unified_p50" && "$PY" sweep9.py --export "$CK" "$RAW" > /dev/null )
"$PY" -c "import sys; sys.path.insert(0, '$R/compose'); import mirror_avg as M; M.wrap_dir('$RAW', '$O', 6)" > /dev/null
rm -rf "$RAW"; echo "exported $O"
