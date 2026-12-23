#!/usr/bin/env bash
# Run ON A LAPTOP: all three lanes of the 45-minute `rpi45` bench against emulated brains, then merge them.
# This is the screening path — many policies, no boards.
#
#   POLICY=policies/<name>/final.pt bash emu/run_emu_rig.sh              # three lanes, then merge
#   POLICY=… LANES="A B" bash emu/run_emu_rig.sh                         # fewer lanes (merged --partial)
#   POLICY=… JOBS_N=3 bash emu/run_emu_rig.sh                            # three lanes at once
#
# The three lanes are the same split the boards use, so a screening result and a board result are about the
# same jobs and can be compared job by job. They land under <out>/emu/lane{A,B,C} — never beside a board's
# lanes, because `hil.py merge` refuses a board lane and a replayed lane in one verdict.
#
# WHAT THIS IS: a filter. Every verdict here reads SCREENING, carries `readiness: false`, and names the card
# it replayed. The compute the robot would spend is the card's — a board's measurement of this policy, taken
# earlier, replayed per tick. The policies that come out of this still have to run on the boards.
#
# WHAT IT CANNOT SEE: the card reproduces the board's distribution of compute times, not the way its slow
# ticks cluster. For a policy sitting close to the 20 ms period that flatters it. The `too_slow` counter in
# each run and the A/B against a board are what keep that visible.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

LANES="${LANES:-A B C}"
JOBS_N="${JOBS_N:-1}"
SENSOR_PORT="${SENSOR_PORT:-47010}"
TARGET_PORT="${TARGET_PORT:-47031}"
EMU_OUT="$OUT/emu"
mkdir -p "$EMU_OUT"

STAMP="$OUT/preflight/emu/preflight_ok.json"
[ -f "$STAMP" ] || { echo "[emu] no $STAMP — run emu/preflight_emu.sh first" >&2; exit 2; }
"$PY" -c "
import json, sys
s = json.load(open(sys.argv[1]))
if not s.get('ok'):
    print('[emu] preflight did not pass: ' + '; '.join(s.get('problems') or ['unknown']), file=sys.stderr)
    raise SystemExit(2)
if (s.get('pi_handshake') or {}).get('rig') != 'emu':
    print('[emu] REFUSING: that stamp is from a BOARD, not an emulator. Screening lanes and board lanes keep '
          'separate directories so a merge cannot mix them.', file=sys.stderr)
    raise SystemExit(2)" "$STAMP"

# One brain, one port pair per lane: three lanes answered by one brain would interleave their ticks, and the
# dwell each run sees would be another run's queue rather than the card's time.
start_brain() {    # lane, sensor port, target port, seed
  local lane="$1" sp="$2" tp="$3" seed="$4" log="$EMU_OUT/brain_lane$lane.log"
  pkill -f "onboard.py.*--sensor-port $sp" 2>/dev/null || true
  nohup "$PY" "$HIL/onboard.py" --policy "$POL" --listen 127.0.0.1 \
    --sensor-port "$sp" --target-port "$tp" --js none --threads 1 \
    --emulate "$CARD" --io-card "$IO_CARD" --emu-seed "$seed" --emu-mode "$EMU_MODE" \
    --emu-max-card-age-h "$MAX_CARD_AGE_H" $ANY_BOARD_FLAG \
    --log "$EMU_OUT/lane${lane}_brain_ticks.csv" --duration 86400 > "$log" 2>&1 &
  echo $! > "$EMU_OUT/brain_lane$lane.pid"
  for _ in $(seq 1 900); do grep -q listening "$log" 2>/dev/null && break; sleep 0.1; done
  grep -q listening "$log" || { echo "[emu] lane $lane brain did not come up:" >&2; tail -20 "$log" >&2; return 1; }
}

stop_brains() {
  for f in "$EMU_OUT"/brain_lane*.pid; do
    [ -f "$f" ] || continue
    kill "$(cat "$f")" 2>/dev/null || true
    rm -f "$f"
  done
}
trap stop_brains EXIT

run_lane() {       # lane, sensor port, target port
  local lane="$1" sp="$2" tp="$3" rc=0
  # --allow-emu is the host's half of the declaration: without it s2r_hil.py refuses an emulated brain the
  # same way it refuses an injected delay, so a screening run cannot happen by accident.
  "$PY" "$HIL/hil.py" bench --policy "$POL" --jobs-file "$JOBS" --lane "$lane" \
    --gate off --allow-emu --pi 127.0.0.1 --sensor-port "$sp" --target-port "$tp" \
    --out "$EMU_OUT/lane$lane" ${EXTRA:-} || rc=$?
  echo "[emu] lane $lane exit $rc -> $EMU_OUT/lane$lane/report.md"
  return 0                     # one lane's FAIL is a result, not a reason to drop the others
}

i=0
pids=()
for lane in $LANES; do
  sp=$((SENSOR_PORT + 2 * i)); tp=$((TARGET_PORT + 2 * i))
  # One seed per lane, so the three lanes do not replay the same tick-by-tick sequence. Fixed, not from the
  # clock: re-running a lane has to draw the same times, or a resumed lane would not match its own rows.
  start_brain "$lane" "$sp" "$tp" "$((EMU_SEED + i))" || exit 2
  echo "[emu] lane $lane: brain on :$sp, physics -> $EMU_OUT/lane$lane"
  if [ "$JOBS_N" -gt 1 ]; then
    run_lane "$lane" "$sp" "$tp" &
    pids+=($!)
    [ "${#pids[@]}" -ge "$JOBS_N" ] && { wait "${pids[0]}"; pids=("${pids[@]:1}"); }
  else
    run_lane "$lane" "$sp" "$tp"
  fi
  i=$((i + 1))
done
for p in "${pids[@]:-}"; do [ -n "$p" ] && wait "$p"; done
stop_brains

# The merge refuses lanes that disagree on the card, so this is also the check that all three replayed one
# board. --partial when a lane was skipped: fewer than three lanes is a third of the jobs missing.
dirs=()
for lane in $LANES; do [ -f "$EMU_OUT/lane$lane/report.json" ] && dirs+=("$EMU_OUT/lane$lane"); done
[ "${#dirs[@]}" -gt 0 ] || { echo "[emu] no lane produced a report" >&2; exit 2; }
part=""
[ "${#dirs[@]}" -lt 3 ] && part="--partial"
rc=0
"$PY" "$HIL/hil.py" merge "${dirs[@]}" $part --out "$EMU_OUT/merged" || rc=$?
echo
echo "[emu] merged -> $EMU_OUT/merged/report.md  (exit $rc)"
echo "[emu] This is a SCREENING result on card ${CARD_SHA:0:12}…, not a readiness verdict. The policies that"
echo "      pass here are the ones worth 45 minutes of a board's time; run them through run_local_ab.sh and"
echo "      laneC/ before anything is called ready."
exit "$rc"
