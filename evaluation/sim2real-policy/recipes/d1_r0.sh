#!/bin/bash
# Usage: bash recipes/NAME.sh [full]
#   (default)  retrain only the LAST phase-1 stage from the shipped warm-start checkpoint, then phase 2 + export + envsuite
#   full       re-run every earlier stage of the chain too (many GPU-hours; see README)
source "$(dirname "$0")/common.sh"
FULL=${1:-}
# d1_r0 = c4_lateral -> d1_full_dr (RMA9 task, full benchmark randomisation), then phase 2 and export
C4=warmstarts/c4_lateral_it999.pt
if [ "$FULL" = full ]; then SKIP_FINISH=1 bash recipes/c4_r0.sh full; C4="$(latest_run c4_lateral)/model_999.pt"; fi
stage d1_full_dr "$C4" 1500 1.5e-4 0.006
finish d1_r0 "$(latest_run d1_full_dr)/model_1499.pt" d1_full_dr rma9
