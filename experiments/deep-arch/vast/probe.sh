#!/usr/bin/env bash
# Phase 0 on one RTX 5090 (preset probe; PLAN_vast.md), finished in under 1 hour (coordinator,
# 1 Dec: the vast budget is small): three steps with fixed time limits, each runs even if the one
# before failed, and every result goes to $RESULTS/probe.
#   1. CPU test suite on the box (checks the build)              <= TESTS_TIMEOUT_S  (900)
#   2. S4 smoke, 200 steps per robot count (vast/s4_smoke.sh)    <= SMOKE_TIMEOUT_S  (900)
#   3. one S2 round-4 run r4o_N1_s0 for 300 updates (old data)   <= S2_TIMEOUT_S     (1200)
# The limits are implementer choices that add up to 50 min plus setup; set max_hours to cover
# setup + 1 h. Step 3 needs the round-4 chain inputs (see round4_chain.sh) and the old-data
# pack build counts against its limit.
source "$(dirname "$0")/common.sh"
OUT_ROOT="${OUT:-$RESULTS/probe}"
TESTS_TIMEOUT_S="${TESTS_TIMEOUT_S:-900}"
SMOKE_TIMEOUT_S="${SMOKE_TIMEOUT_S:-900}"
S2_TIMEOUT_S="${S2_TIMEOUT_S:-1200}"
log_revision "$OUT_ROOT" "TESTS_TIMEOUT_S=$TESTS_TIMEOUT_S" "SMOKE_TIMEOUT_S=$SMOKE_TIMEOUT_S" \
    "S2_TIMEOUT_S=$S2_TIMEOUT_S"
declare -A STATUS
cd "$REPO" || exit 1

run timeout "$TESTS_TIMEOUT_S" "$PY" -m tests.run_all > "$OUT_ROOT/tests.log" 2>&1
STATUS[tests]=$?
run env OUT="$OUT_ROOT/s4_smoke" STEPS=200 WARMUP_STEPS=20 \
    timeout "$SMOKE_TIMEOUT_S" bash "$REPO/vast/s4_smoke.sh" > "$OUT_ROOT/s4_smoke.log" 2>&1
STATUS[s4_smoke]=$?
run env OUT="$OUT_ROOT/s2_probe" OLD_RUNS=r4o_N1_s0 REFERENCE_UPDATES=300 RUNS_PER_GPU=1 \
    timeout "$S2_TIMEOUT_S" bash "$REPO/vast/round4_chain.sh" > "$OUT_ROOT/s2_probe.log" 2>&1
STATUS[s2_probe]=$?
for step in tests s4_smoke s2_probe; do echo "$step exit ${STATUS[$step]}"; done |
    tee "$OUT_ROOT/probe_status.txt"
