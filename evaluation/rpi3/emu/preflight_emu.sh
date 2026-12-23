#!/usr/bin/env bash
# Run ON A LAPTOP, before a screening bench. Proves this machine can replay a board: the card is this
# policy's, it is fresh, an emulated brain is answering, and this xTerra tree is the packaged commit.
#
#   POLICY=policies/<name>/final.pt bash emu/preflight_emu.sh            # check the card and the brain
#   POLICY=… bash emu/preflight_emu.sh brain                             # start the brain, then check
#
# It writes preflight_ok.json with `rig: emu`, which is what keeps these stamps from being compared with a
# board's: `hil.py preflight --compare` refuses a mix, and so does `hil.py merge`.
#
# What this does NOT prove: that the policy is ready. The compute these runs are scored against is the
# board's earlier measurement replayed from a card, not a measurement of these runs. See the README.
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

SENSOR_PORT="${SENSOR_PORT:-47010}"
TARGET_PORT="${TARGET_PORT:-47031}"
BRAIN_LOG="$OUT/emu/brain.log"

echo "[emu] policy $POLICY  (${POL_SHA:0:12}…)"
echo "[emu] card   $(basename "$CARD")  (${CARD_SHA:0:12}…)  mode $EMU_MODE  seed $EMU_SEED"
echo "[emu] io     $(basename "$IO_CARD")"
echo "[emu] tree   ${HAVE_CODE_SHA:0:12}"

# A brain on this machine, replaying the card. Started here only on request: on a laptop that is also running
# a timed board lane, these processes would steal the cores that lane's wall time is measured with.
if [ "${1:-}" = "brain" ]; then
  mkdir -p "$OUT/emu"
  pkill -f "onboard.py.*--sensor-port $SENSOR_PORT" 2>/dev/null || true
  nohup "$PY" "$HIL/onboard.py" --policy "$POL" --listen 127.0.0.1 \
    --sensor-port "$SENSOR_PORT" --target-port "$TARGET_PORT" --js none --threads 1 \
    --emulate "$CARD" --io-card "$IO_CARD" --emu-seed "$EMU_SEED" --emu-mode "$EMU_MODE" \
    --emu-max-card-age-h "$MAX_CARD_AGE_H" $ANY_BOARD_FLAG \
    --log "$OUT/emu/brain_ticks.csv" --duration 86400 > "$BRAIN_LOG" 2>&1 &
  for _ in $(seq 1 600); do grep -q listening "$BRAIN_LOG" 2>/dev/null && break; sleep 0.1; done
  grep -q listening "$BRAIN_LOG" || { echo "[emu] the brain did not come up:" >&2; tail -20 "$BRAIN_LOG" >&2; exit 2; }
  echo "[emu] brain up on :$SENSOR_PORT (log $BRAIN_LOG)"
fi

rc=0
"$PY" "$HIL/hil.py" preflight --policy "$POL" --lane "${LANE:-A}" --pi 127.0.0.1 \
  --sensor-port "$SENSOR_PORT" --target-port "$TARGET_PORT" --threads 1 --timeout-s 20 \
  --emu-card "$CARD" $ANY_BOARD_FLAG \
  ${WANT_CODE_SHA:+--expect-code-sha "$WANT_CODE_SHA"} --out "$OUT/preflight/emu" || rc=$?

if [ "$rc" -ne 0 ]; then
  echo "[emu] NOT READY (exit $rc). Nothing was run." >&2
  echo "      If the brain is not there: POLICY=$POLICY bash emu/preflight_emu.sh brain" >&2
  exit "$rc"
fi
echo "[emu] ready. Stamp: $OUT/preflight/emu/preflight_ok.json  (rig: emu)"
echo "[emu] then:  POLICY=$POLICY bash emu/run_emu_rig.sh"
