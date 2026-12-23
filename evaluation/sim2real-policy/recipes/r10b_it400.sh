#!/bin/bash
# Usage: bash recipes/NAME.sh [full]
#   (default)  retrain only the LAST phase-1 stage from the shipped warm-start checkpoint, then phase 2 + export + envsuite
#   full       re-run every earlier stage of the chain too (many GPU-hours; see README)
source "$(dirname "$0")/common.sh"
FULL=${1:-}
# r10b_it400 = c4_lateral -> r10a (stopped at iteration 300) -> r10b (planned 1800, stopped at iteration 400)
C4=warmstarts/c4_lateral_it999.pt; A=warmstarts/r10a_it300.pt
if [ "$FULL" = full ]; then
  C4="$(latest_run c4_lateral)/model_999.pt"
  stage r10a "$C4" 1600 3e-4 0.003 300
  A="$(latest_run r10a)/model_300.pt"
fi
stage r10b "$A" 1800 3e-4 0.003 400
finish r10b_it400 "$(latest_run r10b)/model_400.pt" r10b
