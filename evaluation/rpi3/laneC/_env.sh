#!/usr/bin/env bash
# Sourced by preflight.sh and run_lane_c.sh. Resolves the tree, the policy and the board, and refuses a lane
# that is not the same bench as the other two: a different jobs file or a different commit is how three
# machines quietly stop measuring one thing.
#
# Env: XT=<xTerra tree> PY=<python> POLICY=<policy path> PI=<board ip> SENSOR_PORT=47010 TARGET_PORT=47031
#      OUT=<dir>  ALLOW_CODE_MISMATCH=1 (records the difference instead of refusing — the merge will still
#      refuse it, so only for a dry check)

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
XT="${XT:-$(cd "$PKG/../xTerra" 2>/dev/null && pwd || true)}"
[ -n "$XT" ] && [ -f "$XT/ops_kit/hil/hil.py" ] || {
  echo "[laneC] no xTerra tree: set XT=/path/to/xTerra (this package holds no harness code)" >&2; exit 2; }
PY="${PY:-$XT/.mujoco-venv/bin/python}"
[ -x "$PY" ] || PY="python3"
HIL="$XT/ops_kit/hil"
JOBS="$PKG/lanes/rpi45/rpi45.yaml"

POLICY="${POLICY:?set POLICY=policies/<name>/final.pt (relative to the xTerra tree, or absolute)}"
case "$POLICY" in /*) POL="$POLICY";; *) POL="$XT/$POLICY";; esac
[ -f "$POL" ] || { echo "[laneC] no policy at $POL" >&2; exit 2; }

PI="${PI:?set PI=<the ip of your Pi>   (find it with: bash $XT/ops_kit/hil/hil_farm.sh find)}"
SENSOR_PORT="${SENSOR_PORT:-47010}"     # where the brain listens, as START_BRAIN.sh starts it
TARGET_PORT="${TARGET_PORT:-47031}"     # where this laptop listens for that brain's targets

read -r WANT_BENCH_SHA WANT_CODE_SHA BENCH_NAME <<< "$("$PY" -c "
import json, sys
m = json.load(open(sys.argv[1]))
print(m.get('bench_sha256') or '-', m.get('xterra_sha') or '-', m.get('bench') or 'rpi45')" "$PKG/manifest.json")"

HAVE_BENCH_SHA="$("$PY" -c "
import hashlib, sys
print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())" "$JOBS")"
[ "$HAVE_BENCH_SHA" = "$WANT_BENCH_SHA" ] || {
  echo "[laneC] REFUSING: $JOBS is not the file this package was built from" >&2
  echo "        here ${HAVE_BENCH_SHA:0:12}…, expected ${WANT_BENCH_SHA:0:12}… — copy the package again" >&2
  echo "        (the three lanes are one bench only while all three hash the same jobs file)" >&2; exit 2; }

HAVE_CODE_SHA="$(git -C "$XT" rev-parse HEAD 2>/dev/null || echo "")"
if [ "$WANT_CODE_SHA" != "-" ] && [ "$HAVE_CODE_SHA" != "$WANT_CODE_SHA" ]; then
  echo "[laneC] REFUSING: your xTerra is at ${HAVE_CODE_SHA:0:12}…, this bench was packaged for" >&2
  echo "        ${WANT_CODE_SHA:0:12}…  →  git -C $XT fetch && git -C $XT checkout $WANT_CODE_SHA" >&2
  echo "        hil.py merge refuses lanes whose code sha differs, so a run now would not count." >&2
  [ -n "${ALLOW_CODE_MISMATCH:-}" ] || exit 2
  echo "[laneC] ALLOW_CODE_MISMATCH is set: continuing, but this lane cannot be merged." >&2
fi
if [ -n "$(git -C "$XT" status --porcelain --untracked-files=no 2>/dev/null)" ]; then
  echo "[laneC] note: your xTerra tree has uncommitted changes; the sha above does not fully describe it."
fi
if [ "$("$PY" -c "
import json, sys; print(json.load(open(sys.argv[1])).get('xterra_dirty'))" "$PKG/manifest.json")" = "True" ]; then
  echo "[laneC] WARNING: this package was built from a tree with uncommitted changes. Matching the commit"
  echo "        above does not then prove you have the same harness as lanes A and B — ask them to commit"
  echo "        and rebuild the package before this run is treated as one bench."
fi

# The same id the other two laptops derive: sha256 of the jobs file and of the policy, nothing from the clock.
# That is what lets three machines that never talk name one experiment, and what merge checks.
EXP="$("$PY" - "$HIL" "$JOBS" "$POL" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import lanes as LN
from hil import _policy_sha
bench = LN.load_jobs_file(sys.argv[2])
print(LN.experiment_id(bench["name"], jobs_sha=bench["sha256"], policy_sha=_policy_sha(sys.argv[3])))
PY
)"
OUT="${OUT:-$XT/runs/rpi3/$EXP}"
mkdir -p "$OUT"
