#!/usr/bin/env bash
# Sourced by preflight_emu.sh and run_emu_rig.sh. The laneC/_env.sh checks, plus the two cards that stand in
# for a board: a replayed lane is only as honest as the card it replays, so the card is resolved and checked
# here rather than inside each script.
#
# Env: XT=<xTerra tree> PY=<python> POLICY=<policy path> OUT=<dir>
#      CARD=<compute card json>  IO_CARD=<io card json>   (default: emu/cards/, picked by policy sha)
#      EMU_MODE=declare|sleep  EMU_SEED=<int>  MAX_CARD_AGE_H=24
#      ALLOW_CODE_MISMATCH=1 (records the difference instead of refusing)

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# The replaying brain runs here, so there is no board to name. Set before sourcing: laneC/_env.sh requires PI,
# which is right for a lane answered by a Pi and meaningless for one answered by a card.
PI="${PI:-127.0.0.1}"
. "$PKG/laneC/_env.sh"

EMU_MODE="${EMU_MODE:-declare}"
EMU_SEED="${EMU_SEED:-0}"
MAX_CARD_AGE_H="${MAX_CARD_AGE_H:-24}"
CARDS="$PKG/emu/cards"
# ANY_BOARD=1 allows a card that was not recorded on an ARM Linux board. Only for checking the replay against
# the machine that recorded the card; a laptop's card gives the policy back most of its compute budget.
ANY_BOARD_FLAG=""
[ -n "${ANY_BOARD:-}" ] && ANY_BOARD_FLAG="--emu-any-board"

# The compute card belongs to one (policy, deploy) pair, so it is found by the policy's sha and not by name:
# a card for another policy is not a slower measurement of this one, it is a measurement of something else.
POL_SHA="$("$PY" - "$HIL" "$POL" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from hil import _policy_sha
print(_policy_sha(sys.argv[2]))
PY
)"
if [ -z "${CARD:-}" ]; then
  CARD="$("$PY" - "$CARDS" "$POL_SHA" <<'PY'
import json, pathlib, sys
want = sys.argv[2]
for p in sorted(pathlib.Path(sys.argv[1]).glob("compute_*.json")):
    try:
        c = json.loads(p.read_text())
    except (OSError, ValueError):
        continue
    if str(c.get("policy_sha256") or "") == want:
        print(p)
        break
PY
)"
fi
[ -n "${CARD:-}" ] && [ -f "$CARD" ] || {
  echo "[emu] no compute card for this policy in $CARDS" >&2
  echo "      A card is recorded ON A BOARD, from a real run of this policy:" >&2
  echo "        (on the Pi)  python ops_kit/hil/hil.py card compute POLICY --from-ticks <run>_ticks.csv" >&2
  echo "      Without one there is nothing to replay, and a laptop's own compute time is a laptop's." >&2
  exit 2; }

if [ -z "${IO_CARD:-}" ]; then
  IO_CARD="$("$PY" -c "
import pathlib, sys
g = sorted(pathlib.Path(sys.argv[1]).glob('io_*.json'))
print(g[0] if g else '')" "$CARDS")"
fi
[ -n "${IO_CARD:-}" ] && [ -f "$IO_CARD" ] || {
  echo "[emu] no I/O card in $CARDS" >&2
  echo "      Recorded from one short HIL run per board:" >&2
  echo "        python ops_kit/hil/hil.py card io <run>_ticks.csv" >&2
  exit 2; }

CARD_SHA="$("$PY" - "$HIL" "$CARD" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import emulate as EMU
print(EMU.sha256_file(sys.argv[2]))
PY
)"
