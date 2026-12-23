#!/usr/bin/env bash
# build_final.sh [OUT_DIR] : rebuild the submitted policy from the five component nets in ../components.
#   1. gear chain (build_chain.sh)  2. stair router on top (build_stairs.py --low-max 2.4 --fast-recent 3.5)
#   3. export_submission.py: strip debug info, write final_weights.pt, copy deploy.yaml / agent.yaml
#   4. check_parity.py against ../../submission/final.pt (expects max diff 0)
set -eo pipefail
B="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$B/.." && pwd)"; C="$R/components"
O="${1:-$R/rebuild}"; mkdir -p "$O"
set -a; source "$R/sim/local.env"; set +a
"$B/build_chain.sh" "$C/roll_R7" "$C/mid_L23" "$C/mid_L23" "$C/sprint_H15b" "$C/lateral_lowb8" "$O/chain"
"$PY" "$B/build_stairs.py" "$O/chain" "$O/stairs" --s8 "$C/stair_s8" --low-max 2.4 --fast-recent 3.5
"$PY" "$B/export_submission.py" "$O/stairs" "$O/submission" --agent "$R/training/args/sf_L23_agent.yaml"
"$PY" "$B/check_parity.py" "$O/submission/final.pt" "$R/../submission/final.pt"
