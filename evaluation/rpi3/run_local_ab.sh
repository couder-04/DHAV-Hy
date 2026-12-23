#!/usr/bin/env bash
# Run ON THE LAPTOP THAT HAS TWO PIs: lanes A and B of the 45-minute `rpi45` bench, in parallel, into two
# separate directories. Lane C belongs to the other laptop and is never started from here.
#
#   POLICY=policies/<name>/final.pt bash run_local_ab.sh bringup     # push the policy + sweep each board
#   POLICY=policies/<name>/final.pt bash run_local_ab.sh brains      # start a brain on each board
#   POLICY=policies/<name>/final.pt bash run_local_ab.sh preflight   # boards, policy, threads, code sha
#   POLICY=policies/<name>/final.pt bash run_local_ab.sh             # preflight, then both lanes (~45 min)
#   POLICY=policies/<name>/final.pt bash run_local_ab.sh merge       # one verdict once lane C is back
#
# The two lanes are one bench with lane C only because all three pass the SAME jobs file and differ only in
# `--lane`. The experiment id is derived from that file's sha256 and the policy's, so the three machines
# arrive at the same id without talking to each other, and `hil.py merge` refuses lanes that disagree.
#
# A lane that stops on a dead link exits 3 and writes an INTERRUPTED report; re-run the same command and it
# resumes, skipping every job it already scored. Nothing re-runs an episode that has a result.
#
# Env: XT=<xTerra tree> PY=<python> POLICY=<policy path> OUT=<dir>
#      LANE_A=ip:target_port[:sensor_port] LANE_B=…   EXTRA="extra hil.py bench flags"
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XT="${XT:-$(cd "$PKG/../xTerra" 2>/dev/null && pwd || true)}"
[ -n "$XT" ] && [ -f "$XT/ops_kit/hil/hil.py" ] || {
  echo "[ab] no xTerra tree: set XT=/path/to/xTerra (this package holds no harness code)" >&2; exit 2; }
PY="${PY:-$XT/.mujoco-venv/bin/python}"
HIL="$XT/ops_kit/hil"
# The bench every lane passes. Override only to rehearse the plumbing on a short file: a lane run from a
# different file has a different sha, and the merge refuses to score it with the others.
JOBS="${JOBS:-$PKG/lanes/rpi45/rpi45.yaml}"
# Internet Sharing (bridge100) hands these out by DHCP: check with `bash $XT/ops_kit/hil/hil_farm.sh find`.
LANE_A="${LANE_A:-192.168.2.12:47011:47010}"
LANE_B="${LANE_B:-192.168.2.13:47021:47010}"

cmd="${1:-run}"
POLICY="${POLICY:?set POLICY=policies/<name>/final.pt (relative to the xTerra tree, or absolute)}"
case "$POLICY" in /*) POL="$POLICY";; *) POL="$XT/$POLICY";; esac
[ -f "$POL" ] || { echo "[ab] no policy at $POL" >&2; exit 2; }

# This bench is lane-filtered, not sharded. `hil_farm.sh` with its two boards would cut the ladder into k/2
# slices, and a k/2 lane can never be merged with the other laptop's k/3 one.
case " ${EXTRA:-} " in *" --shard "*)
  echo "[ab] --shard is refused here: the three lanes are selected by --lane, and a k/2 shard would not be" >&2
  echo "     the same bench as lane C's k/3. The full ladder's shards are in lanes/full/." >&2; exit 2;; esac

read -r A_IP A_TP A_SP <<< "$(echo "$LANE_A" | awk -F: '{print $1, $2, ($3 == "" ? 47010 : $3)}')"
read -r B_IP B_TP B_SP <<< "$(echo "$LANE_B" | awk -F: '{print $1, $2, ($3 == "" ? 47010 : $3)}')"
[ "$A_TP" != "$B_TP" ] || { echo "[ab] both lanes listen on :$A_TP; this Mac can bind it once" >&2; exit 2; }
[ "$A_IP:$A_SP" != "$B_IP:$B_SP" ] || { echo "[ab] both lanes point at the same brain $A_IP:$A_SP" >&2; exit 2; }

# The id the bench will derive on every machine: sha256 of the jobs file and of the policy. Deriving it here
# too means the out directories are named for the experiment before the first episode runs.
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
WANT_SHA="$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1])).get('xterra_sha') or '')" "$PKG/manifest.json")"
mkdir -p "$OUT"

# hil_farm.sh pushes and starts the brain by a path that must exist on the Mac AND on the board
farm() {
  case "$POLICY" in /*) echo "[ab] $1 needs POLICY relative to the xTerra root (it is used on the Pi too)" >&2
                       exit 2;; esac
  LANES="A:$A_IP:$A_TP:$A_SP B:$B_IP:$B_TP:$B_SP" bash "$HIL/hil_farm.sh" "$1" "$POLICY"
}

# rsync the policy to both boards and run each one's thread sweep. Preflight needs that report: without it
# nothing has measured whether this board keeps up with the 20 ms policy period.
do_bringup() { farm bringup; }
do_brains()  { farm brains; }

do_preflight() {
  local bad=0
  for lane in A B; do
    local ip tp sp
    if [ "$lane" = A ]; then ip="$A_IP"; tp="$A_TP"; sp="$A_SP"; else ip="$B_IP"; tp="$B_TP"; sp="$B_SP"; fi
    "$PY" "$HIL/hil.py" preflight --policy "$POL" --lane "$lane" --pi "$ip" \
      --sensor-port "$sp" --target-port "$tp" --threads 1 \
      ${WANT_SHA:+--expect-code-sha "$WANT_SHA"} --out "$OUT/preflight/lane$lane" || bad=1
  done
  [ "$bad" -eq 0 ] || { echo "[ab] preflight refused a lane (above). Nothing was run." >&2; return 2; }
  # The two boards must also match each other, not only the bench: one CPU wheel and one CUDA wheel, or two
  # different policies, would merge into one pass rate that describes neither.
  "$PY" "$HIL/hil.py" preflight --compare "$OUT/preflight/laneA" "$OUT/preflight/laneB" || return 2
  echo "[ab] lanes A and B are ready. Lane C is preflighted on the other laptop (laneC/preflight.sh)."
}

do_run() {
  local extra=(); [ -n "${EXTRA:-}" ] && read -r -a extra <<< "$EXTRA"
  local pids=() pid rc i lane ip tp sp
  echo "[ab] experiment $EXP -> $OUT  (45-minute bench: 103 jobs on A, 103 on B, 102 waiting for C)"
  for lane in A B; do
    if [ "$lane" = A ]; then ip="$A_IP"; tp="$A_TP"; sp="$A_SP"; else ip="$B_IP"; tp="$B_TP"; sp="$B_SP"; fi
    # --gate off: preflight already did the P0-06 runtime check on this board, and pass 1 of this bench is
    # every stage-1 case anyway — a smoke gate would run them twice inside a bench that is timed.
    "$PY" "$HIL/hil.py" bench --policy "$POL" --jobs-file "$JOBS" --lane "$lane" \
      --gate off --pi "$ip" --sensor-port "$sp" --target-port "$tp" \
      --out "$OUT/lane$lane" "${extra[@]+${extra[@]}}" > "$OUT/lane$lane.stdout.log" 2>&1 &
    pid="$!"
    pids+=("$pid")
    echo "  lane $lane -> $ip (sensors :$sp, targets :$tp) -> $OUT/lane$lane (pid $pid)"
  done
  i=0
  for pid in "${pids[@]}"; do
    rc=0; wait "$pid" || rc=$?
    if [ "$i" -eq 0 ]; then lane=A; else lane=B; fi
    echo "[ab] lane $lane exit $rc: $(grep -E '^\[hil\] lane' "$OUT/lane$lane.stdout.log" | tail -1 || true)"
    if [ "$rc" -eq 3 ]; then grep -E 'STOPPING the lane' "$OUT/lane$lane.stdout.log" >&2 || true; fi
    i=$((i + 1))
  done
  echo "[ab] lanes A and B are done. The verdict needs lane C: copy the other laptop's laneC directory into"
  echo "     $OUT/laneC, then run: bash run_local_ab.sh merge"
}

do_merge() {
  local dirs=("$OUT/laneA" "$OUT/laneB") rc=0
  for d in "${dirs[@]}"; do
    [ -f "$d/report.json" ] || { echo "[ab] no report in $d: that lane has not finished" >&2; exit 2; }
  done
  if [ -f "$OUT/laneC/report.json" ]; then
    "$PY" "$HIL/hil.py" merge "${dirs[@]}" "$OUT/laneC" --out "$OUT/merged" || rc=$?
    echo "[ab] merged verdict -> $OUT/merged/report.md (exit $rc: 0 PASS / not scored, 1 FAIL, 3 RERUN NEEDED)"
    return $rc
  fi
  echo "[ab] lane C is not here. Merging A and B as a PARTIAL diagnostic: it is not a verdict on the policy," >&2
  echo "     because a third of the bench has not been run." >&2
  "$PY" "$HIL/hil.py" merge "${dirs[@]}" --partial --out "$OUT/merged_partial" || rc=$?
  echo "[ab] partial report -> $OUT/merged_partial/report.md (merge exit $rc). The report is labelled PARTIAL"
  echo "     and names the missing lane; the bench has no verdict until lane C is merged in."
  return 3
}

case "$cmd" in
  bringup)   do_bringup;;
  brains)    do_brains;;
  preflight) do_preflight;;
  merge)     do_merge;;
  run)       do_preflight && do_run && do_merge || exit $?;;
  *) echo "usage: [POLICY=…] bash run_local_ab.sh [bringup|brains|preflight|run|merge]" >&2; exit 2;;
esac
