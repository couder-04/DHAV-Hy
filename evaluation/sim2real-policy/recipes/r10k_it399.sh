#!/bin/bash
# Usage: bash recipes/NAME.sh [full]
#   (default)  retrain only the LAST phase-1 stage from the shipped warm-start checkpoint, then phase 2 + export + envsuite
#   full       re-run every earlier stage of the chain too (many GPU-hours; see README)
source "$(dirname "$0")/common.sh"
FULL=${1:-}
# r10k_it399 = ... -> r10j (500) -> r10k (400; r10j + much sharper heading-drift penalty)
J=warmstarts/r10j_it499.pt
[ "$FULL" = full ] && { SKIP_FINISH=1 bash recipes/r10j_it499.sh full; J="$(latest_run r10j)/model_499.pt"; }
stage r10k "$J" 400 1.5e-4 0.003
finish r10k_it399 "$(latest_run r10k)/model_399.pt" r10k
