#!/bin/bash
# Usage: bash recipes/NAME.sh [full]
#   (default)  retrain only the LAST phase-1 stage from the shipped warm-start checkpoint, then phase 2 + export + envsuite
#   full       re-run every earlier stage of the chain too (many GPU-hours; see README)
source "$(dirname "$0")/common.sh"
FULL=${1:-}
# c4_r0 = rma4_stability_2000 -> c1_selfcoll -> c2_strong -> c4_lateral (RMA9 task), then phase 2 and export
C2=warmstarts/c2_strong_it799.pt
if [ "$FULL" = full ]; then
  stage c1_selfcoll warmstarts/rma4_stability_2000_it1999.pt 1500 3e-4 0.003
  stage c2_strong "$(latest_run c1_selfcoll)/model_1499.pt" 800 1.5e-4 0.003
  C2="$(latest_run c2_strong)/model_799.pt"
fi
stage c4_lateral "$C2" 1000 1.5e-4 0.006
finish c4_r0 "$(latest_run c4_lateral)/model_999.pt" c4_lateral rma9
