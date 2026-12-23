#!/usr/bin/env bash
# Benchmark the recent policies side by side with the organiser-mirror + problem-statement suite.
#
#   bench/test_recent.sh                       # quick preset (~23 cases per policy)
#   CASES=all WORKERS=8 bench/test_recent.sh   # full matrix (~95 cases per policy)
#
# Policies (edit the list below):
#   combined_v2   dark/submission           current submission (1 Dec leaderboard: 2 falls, 1 self-contact, 7.02 m/s)
#   sf28_nov30    dark @ c787840             the 30 Nov submission (5 falls, 6 self-contact, 9.18 m/s), from git history
#   C_field_s0    hybrid_gait/submission     earlier 360-obs submission candidate
#   C_full_s2     hybrid_gait/candidates     best stairs / robust_speed candidate
#   mk7_v1        stable_mk7/combined_v1     base/router lineage of combined_v2
set -euo pipefail
XT="${XT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"     # the xTerra folder
BENCH="$XT/ops_kit/bench"
export DARK_REPO="${DARK_REPO:-$XT/dark}"
PY="${PY:-python3}"
CASES="${CASES:-quick}"
WORKERS="${WORKERS:-$(( $(nproc 2>/dev/null || sysctl -n hw.ncpu) - 1 ))}"
STAMP="$(date +%m%d-%H%M)"
OUT="${OUT:-$BENCH/runs/recent-$STAMP}"
mkdir -p "$OUT/policies"

# the 30 Nov submission straight from git (read-only: git show never touches the working tree)
if [ ! -f "$OUT/policies/sf28_nov30/final.pt" ]; then
  mkdir -p "$OUT/policies/sf28_nov30"
  for f in final.pt deploy.yaml agent.yaml; do
    git -C "$DARK_REPO" show "c787840:submission/$f" > "$OUT/policies/sf28_nov30/$f"
  done
fi

NAMES="combined_v2 sf28_nov30 C_field_s0 C_full_s2 mk7_v1"
pol_for() {            # (no associative arrays: macOS ships bash 3.2)
  case "$1" in
    combined_v2) echo "$DARK_REPO/submission/final.pt" ;;
    sf28_nov30)  echo "$OUT/policies/sf28_nov30/final.pt" ;;
    C_field_s0)  echo "$XT/hybrid_gait/submission/final.pt" ;;
    C_full_s2)   echo "$XT/hybrid_gait/candidates/C_full_s2/final.pt" ;;
    mk7_v1)      echo "$XT/stable_mk7/combined_v1/submission/model.pt" ;;
  esac
}

DONE=""
NDONE=0
for n in $NAMES; do
  p="$(pol_for "$n")"
  if [ ! -f "$p" ]; then echo "[recent] skip $n: $p missing"; continue; fi
  echo "[recent] === $n ($p) ==="
  "$PY" "$BENCH/suite.py" --policy "$p" --dark "$DARK_REPO" --cases "$CASES" --workers "$WORKERS" --out "$OUT/$n" \
    || echo "[recent] $n: suite exited non-zero (see $OUT/$n)"
  if [ -f "$OUT/$n/results.json" ]; then DONE="$DONE $OUT/$n"; NDONE=$((NDONE+1)); fi
done

if [ "$NDONE" -ge 2 ]; then
  # shellcheck disable=SC2086
  "$PY" "$BENCH/compare.py" $DONE | tee "$OUT/COMPARE.txt"
fi
echo "[recent] reports: $OUT/*/REPORT.md, comparison: $OUT/COMPARE.txt"
