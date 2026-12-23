#!/usr/bin/env bash
# Sync score.py to each box, score every candidate TAG on the box that holds its results,
# and print one table. Read-only on all result files. Usage: score_all.sh
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
SCORE="$HERE/score.py"
PY=/venv/main/bin/python
REMOTE_DIR=./work/tools
REMOTE_SCORE=$REMOTE_DIR/score.py
ROOT=./work/eval
PROBE_ROOT=./work/probe

# TAG  BOX  PROBE_DIR (on that box)
ROWS="
F_C_LONG evalhost  $PROBE_ROOT/out_C_LONG
F_ARM_O  evalhost  $PROBE_ROOT/out_ARM_O
F_ARM_CS evalhost2 $PROBE_ROOT/out_ARM_CS
F_ARM_OS evalhost2 $PROBE_ROOT/out_ARM_OS
F_V4ref  evalhost2 $PROBE_ROOT/out_V4base
"

# F_V4ref results live on evalhost2 but its probe dir is on evalhost: copy the probe *.json files over once
# (new dir on evalhost2 only; source untouched). Traces are not needed for scoring.
if ! ssh evalhost2 "test -d $PROBE_ROOT/out_V4base" </dev/null >/dev/null 2>&1; then
  TMPD=$(mktemp -d)
  if timeout 120 scp -q "evalhost:$PROBE_ROOT/out_V4base/*.json" "$TMPD/" </dev/null \
     && ssh evalhost2 "mkdir -p $PROBE_ROOT/out_V4base" </dev/null >/dev/null 2>&1 \
     && timeout 120 scp -q "$TMPD"/*.json "evalhost2:$PROBE_ROOT/out_V4base/" </dev/null; then
    :
  else
    echo "warn: could not copy out_V4base json files to evalhost2" >&2
  fi
  rm -rf "$TMPD"
fi

for box in evalhost evalhost2; do
  ssh "$box" "mkdir -p $REMOTE_DIR" </dev/null >/dev/null 2>&1
  scp -q "$SCORE" "$box:$REMOTE_SCORE" </dev/null || echo "warn: scp of score.py to $box failed" >&2
done

RESULTS=$(mktemp)
echo "$ROWS" | while read -r TAG BOX PDIR; do
  [ -z "$TAG" ] && continue
  line=$(ssh "$BOX" "$PY $REMOTE_SCORE --tag $TAG --probe $PDIR --root $ROOT" </dev/null 2>/dev/null | grep '^{' | tail -1)
  [ -z "$line" ] && line="{\"tag\":\"$TAG\",\"error\":\"SSH_OR_SCORE_FAIL on $BOX\"}"
  echo "$line" >> "$RESULTS"
done

/usr/bin/env python3 - "$RESULTS" <<'PYEOF'
import json, sys

def fmt_matrix(m):
    if m == "MISSING" or m is None:
        return "MISSING"
    return f"{m['pass']}/{m['total']} f{m['falls']} sc{m['sc_runs']}"

print(f"{'TAG':9s} | {'bench mean':>10s} | {'falls':>5s} | {'sc':>4s} | {'MC med speed (per rep)':24s} | {'dash':>18s} | {'env':>18s} | {'probe f/sc/joint':>17s} | {'S':>5s} | missing")
for line in open(sys.argv[1]):
    line = line.strip()
    if not line:
        continue
    r = json.loads(line)
    if "error" in r:
        print(f"{r['tag']:9s} | {r['error']}")
        continue
    bm = r["bench_pass_mean"]
    bm = "MISSING" if bm == "MISSING" else f"{bm:.1f}"
    falls = sum(f for f in r["bench_falls"] if f != "MISSING")
    sc = sum(s for s in r["bench_sc_runs"] if s != "MISSING")
    mc = "/".join("MISS" if v == "MISSING" else (v if v == "NA" else f"{v:.2f}") for v in r["bench_mc_med_peak"])
    p = r["probe"]
    pr = "MISSING" if p == "MISSING" else f"{p['falls']}/{p['sc_runs']}/{p['joint_pass']}"
    miss = ",".join(r["missing"]) or "-"
    print(f"{r['tag']:9s} | {bm:>10s} | {falls:5d} | {sc:4d} | {mc:24s} | {fmt_matrix(r['dash']):>18s} | {fmt_matrix(r['env']):>18s} | {pr:>17s} | {r['S']:5d} | {miss}{'' if r['S_complete'] else ' (S partial)'}")
PYEOF
rm -f "$RESULTS"
