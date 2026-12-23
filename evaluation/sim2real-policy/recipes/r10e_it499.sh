#!/bin/bash
# Usage: bash recipes/NAME.sh [full]
#   (default)  retrain only the LAST phase-1 stage from the shipped warm-start checkpoint, then phase 2 + export + envsuite
#   full       re-run every earlier stage of the chain too (many GPU-hours; see README)
source "$(dirname "$0")/common.sh"
FULL=${1:-}
# r10e_it499 = d1_full_dr -> r10e (500 iterations; heading + torque margin + sensor bias only, R10_FULL=0)
D1=warmstarts/d1_full_dr_it1499.pt
[ "$FULL" = full ] && { SKIP_FINISH=1 bash recipes/d1_r0.sh full; D1="$(latest_run d1_full_dr)/model_1499.pt"; }
stage r10e "$D1" 500 1.5e-4 0.003
finish r10e_it499 "$(latest_run r10e)/model_499.pt" r10e
