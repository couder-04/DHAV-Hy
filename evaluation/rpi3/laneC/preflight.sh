#!/usr/bin/env bash
# Run ON THE THIRD LAPTOP, before the bench. Proves this machine can score lane C: the board answers, it runs
# the right policy on one torch thread, its runtime report says it keeps up, and this xTerra tree is the
# commit the package was built for.
#
#   POLICY=policies/<name>/final.pt PI=192.168.2.14 bash laneC/preflight.sh
#   POLICY=… PI_HOST=<ssh host of the Pi> bash laneC/preflight.sh sweep   # the board's runtime report, once
#
# It writes preflight_ok.json. run_lane_c.sh refuses to start without it, and the other laptop compares it
# with lanes A and B before anything is merged. Nothing here runs an episode or touches the policy's score:
# the probe uses run id 0, which the brain answers with a handshake and never steps.
#
# If the board does not answer: is onboard.py running (pi/START_BRAIN.sh on the Pi), is the cable up, and is
# this laptop allowed on the local network (macOS: System Settings > Privacy & Security > Local Network)?
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

STEM="$(basename "${POL%.*}")"
SWEEP="$XT/runs/hil_runtime/${STEM}_threads_laneC.json"

# One sweep per board, before the first preflight: it times the policy ON the Pi and is what says the board
# keeps up with the 20 ms period. Nothing else measures that, and preflight refuses a lane without it.
if [ "${1:-}" = "sweep" ]; then
  PI_HOST="${PI_HOST:?set PI_HOST=<ssh host of your Pi> (the sweep runs on the board, not here)}"
  mkdir -p "$XT/runs/hil_runtime"
  ssh "$PI_HOST" ". ~/.xterra_env && cd ~/xterra && \
    python ops_kit/hil/hil.py runtime pi $POLICY --with load_sim --threads-sweep 1"
  scp -q "$PI_HOST:xterra/runs/hil_runtime/${STEM}_threads.json" "$SWEEP"
  echo "[laneC] runtime report -> $SWEEP"
  echo "[laneC] now: POLICY=$POLICY PI=\$PI bash laneC/preflight.sh"
  exit 0
fi

echo "[laneC] policy $POLICY"
echo "[laneC] board  $PI (sensors :$SENSOR_PORT, this laptop listens for targets on :$TARGET_PORT)"
echo "[laneC] tree   ${HAVE_CODE_SHA:0:12} — the sha this package was built for"

rc=0
"$PY" "$HIL/hil.py" preflight --policy "$POL" --lane C --pi "$PI" \
  --sensor-port "$SENSOR_PORT" --target-port "$TARGET_PORT" --threads 1 --timeout-s 20 \
  ${WANT_CODE_SHA:+--expect-code-sha "$WANT_CODE_SHA"} --out "$OUT/preflight/laneC" || rc=$?

if [ "$rc" -ne 0 ]; then
  echo "[laneC] NOT READY (exit $rc). The reasons are above; fix them and run this again." >&2
  echo "        Nothing was run, so nothing has to be thrown away." >&2
  [ -f "$SWEEP" ] || echo "        For the missing runtime report: PI_HOST=<ssh host> bash laneC/preflight.sh sweep" >&2
  exit "$rc"
fi
echo "[laneC] ready. Stamp: $OUT/preflight/laneC/preflight_ok.json"
echo "[laneC] send that file to whoever runs lanes A and B — they compare the three boards before the bench."
echo "[laneC] then:  POLICY=$POLICY PI=$PI bash laneC/run_lane_c.sh"
