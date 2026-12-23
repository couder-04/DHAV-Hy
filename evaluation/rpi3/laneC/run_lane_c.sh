#!/usr/bin/env bash
# Run ON THE THIRD LAPTOP, after preflight.sh passes. Runs lane C — 102 of the 308 jobs of the 45-minute
# `rpi45` bench — against your Pi, into its own directory.
#
#   POLICY=policies/<name>/final.pt PI=192.168.2.14 bash laneC/run_lane_c.sh           # ~45 min
#   POLICY=… PI=… bash laneC/run_lane_c.sh full                                        # the 4 h ladder lane
#
# The physics runs on this laptop; the Pi only runs onboard.py. Expect ~45 minutes, but that is an estimate
# from one Mac (wall factor 1.6), not a promise about yours — the report records the time it actually took.
#
# If the board dies mid-lane the run stops instead of grinding on, writes an INTERRUPTED report and exits 3.
# Start the brain again and re-run this exact command: finished jobs are kept, only the rest are run.
#
# When it finishes, send the whole lane directory back (it is a few MB without the .npz logs):
#   tar czf laneC.tgz -C <out> laneC && send laneC.tgz
set -euo pipefail
. "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_env.sh"

what="${1:-rpi45}"
STAMP="$OUT/preflight/laneC/preflight_ok.json"
[ -f "$STAMP" ] || { echo "[laneC] no $STAMP — run laneC/preflight.sh first" >&2; exit 2; }
"$PY" -c "
import json, sys
s = json.load(open(sys.argv[1]))
if not s.get('ok'):
    print('[laneC] preflight did not pass: ' + '; '.join(s.get('problems') or ['unknown']), file=sys.stderr)
    raise SystemExit(2)" "$STAMP"

rc=0
if [ "$what" = "full" ]; then
  # The exhaustive ladder, lane C = shard 2/3 of 2140 jobs (lanes/full/lane_C.txt). About 4 hours. Lanes A
  # and B must run 0/3 and 1/3 of the same suite or the three are not one bench.
  echo "[laneC] FULL LADDER, shard 2/3: 713 jobs, about 4 hours. This is not the 45-minute bench."
  "$PY" "$HIL/hil.py" bench --policy "$POL" --suite ladder --batch stage --seeds 0 --shard 2/3 \
    --gate stage1_smoke --pi "$PI" --sensor-port "$SENSOR_PORT" --target-port "$TARGET_PORT" \
    --out "$OUT/full_laneC" ${EXTRA:-} || rc=$?
  echo "[laneC] full lane exit $rc -> $OUT/full_laneC"
else
  # --gate off: preflight already did the runtime check on this board, and pass 1 of this bench is every
  # stage-1 case anyway, so a smoke gate would run them twice inside a bench that is timed.
  "$PY" "$HIL/hil.py" bench --policy "$POL" --jobs-file "$JOBS" --lane C \
    --gate off --pi "$PI" --sensor-port "$SENSOR_PORT" --target-port "$TARGET_PORT" \
    --out "$OUT/laneC" ${EXTRA:-} || rc=$?
  echo "[laneC] lane C exit $rc (0 PASS / not scored, 1 FAIL, 3 RERUN NEEDED or INTERRUPTED, 2 setup)"
  echo "[laneC] report -> $OUT/laneC/report.md"
  echo "[laneC] this lane alone is a third of the bench, not a verdict. Send the directory back:"
  echo "        tar czf laneC.tgz -C \"$(dirname "$OUT/laneC")\" laneC"
fi
exit "$rc"
