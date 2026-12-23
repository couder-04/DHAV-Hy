#!/bin/bash
# Usage: bash recipes/NAME.sh [full]
#   (default)  retrain only the LAST phase-1 stage from the shipped warm-start checkpoint, then phase 2 + export + envsuite
#   full       re-run every earlier stage of the chain too (many GPU-hours; see README)
source "$(dirname "$0")/common.sh"
FULL=${1:-}
# r10j_it499 = d1 -> r10e (500) -> r10f (500, + full realism group) -> r10h (600, + relative low-speed tracking) -> r10j (500, + exact-trot purity)
H=warmstarts/r10h_it599.pt
if [ "$FULL" = full ]; then
  D1=warmstarts/d1_full_dr_it1499.pt
  stage r10e "$D1" 500 1.5e-4 0.003
  stage r10f "$(latest_run r10e)/model_499.pt" 500 1.5e-4 0.003
  stage r10h "$(latest_run r10f)/model_499.pt" 600 1.5e-4 0.003
  H="$(latest_run r10h)/model_599.pt"
fi
stage r10j "$H" 500 1.5e-4 0.003
finish r10j_it499 "$(latest_run r10j)/model_499.pt" r10j
