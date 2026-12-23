#!/usr/bin/env bash
# Score one or both HIM policies on the team's evaluation suite (envsuite).
#
#   tools/bench.sh <assets_dir> [suite] [policy...]
#   tools/bench.sh ~/robot_assets v1.2.1                 # both policies
#   tools/bench.sh ~/robot_assets v1.1 him_s3_mirror     # one policy
#
# <assets_dir> is the robot asset folder envsuite needs (see the envsuite README).
# WORKERS (default 2) sets parallel simulator processes. Each needs about 1 GB of
# RAM, so keep WORKERS x running jobs well under your free memory.
set -euo pipefail

ASSETS="${1:?usage: bench.sh <assets_dir> [suite] [policy...]}"
SUITE="${2:-v1.2.1}"
shift $(( $# >= 2 ? 2 : 1 ))
if [[ $# -gt 0 ]]; then POLICIES=("$@"); else POLICIES=(him_s3 him_s3_mirror); fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENVSUITE="${ENVSUITE:-envsuite}"

export MUJOCO_GL="${MUJOCO_GL:-egl}" OMP_NUM_THREADS=1
for p in "${POLICIES[@]}"; do
  out="$HERE/runs/$SUITE/$p"
  mkdir -p "$(dirname "$out")"
  echo "[bench] $SUITE $p -> $out"
  "$ENVSUITE" run --suite "$SUITE" --policy "$HERE/policies/$p/policy.jit.pt" \
    --assets-dir "$ASSETS" --workers "${WORKERS:-2}" --no-video --out "$out"
done
