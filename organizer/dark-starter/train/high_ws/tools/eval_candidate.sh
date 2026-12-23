#!/usr/bin/env bash
# Evaluate a built candidate composite on the diag bench. RUN ON evalhost.
#
# Usage: bash eval_candidate.sh <candidate_dir_with_final.pt> <tag> [reps="0 1 2"] [workers=12]
#
# Env:
#   STEPS  space-separated subset of: bench dash env gates   (default: all four)
#
# Outputs under ./work/eval/<tag>/:
#   bench_r<r>/ + bench_r<r>.log   86-scenario p50 bench per replicate (run_diag.py)
#   dash/ + dash.log               flat dash matrix (dash.py)
#   env/  + env.log                single-stressor envelope (envelope.py)
#   gates.txt                      go/no-go gates (gates.py)
#   SUMMARY.txt                    one line per step
# Refuses to reuse an existing tag (bench dirs must not mix traces).
set -euo pipefail

die() { echo "[eval] ERROR: $*" >&2; exit 1; }

[ $# -ge 2 ] || die "usage: $0 <candidate_dir> <tag> [reps] [workers]"
CAND="$(readlink -f "$1")"
TAG="$2"
REPS="${3:-0 1 2}"
W="${4:-12}"
STEPS="${STEPS:-bench dash env gates}"

BUNDLE=./work/bundle
PY=/venv/main/bin/python
EVAL=./work/eval/$TAG
[ -f "$CAND/final.pt" ] || die "$CAND/final.pt missing"
[ -f "$CAND/deploy.yaml" ] || die "$CAND/deploy.yaml missing"
[ -e "$EVAL" ] && die "$EVAL already exists; choose a new tag"
mkdir -p "$EVAL"
SUM="$EVAL/SUMMARY.txt"
: > "$SUM"

want() { case " $STEPS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
note() { echo "$*" | tee -a "$SUM"; }

export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$BUNDLE"

note "[eval] tag=$TAG cand=$CAND workers=$W reps=[$REPS] steps=[$STEPS]"
note "[eval] final.pt sha256=$(sha256sum "$CAND/final.pt" | cut -d' ' -f1)"
note "[eval] deploy.yaml sha256=$(sha256sum "$CAND/deploy.yaml" | cut -d' ' -f1)"

# dash.py and envelope.py hard-code $BUNDLE/policy/deploy.yaml (no --deploy flag).
BUNDLE_DEPLOY_SHA=$(sha256sum "$BUNDLE/policy/deploy.yaml" | cut -d' ' -f1)
CAND_DEPLOY_SHA=$(sha256sum "$CAND/deploy.yaml" | cut -d' ' -f1)
if [ "$BUNDLE_DEPLOY_SHA" != "$CAND_DEPLOY_SHA" ]; then
  note "[eval] WARN: candidate deploy.yaml differs from bundle policy/deploy.yaml; dash/env use the bundle one"
fi

BENCH_DIRS=()
if want bench; then
  for r in $REPS; do
    out="$EVAL/bench_r$r"
    log="$EVAL/bench_r$r.log"
    echo "[eval] bench rep $r -> $out" | tee -a "$SUM"
    $PY -W ignore diag/run_diag.py --plant p50 --rep "$r" \
        --policy "$CAND/final.pt" --deploy "$CAND/deploy.yaml" \
        --out "$out" --workers "$W" 2>&1 | tee "$log"
    line=$(grep -E '^\[diag\] [0-9]+/[0-9]+ pass' "$log" || echo "[diag] MISSING pass line (see $log)")
    note "bench r$r: $line"
    BENCH_DIRS+=("$out")
  done
fi

if want dash; then
  $PY -W ignore diag/dash.py --out "$EVAL/dash" --policy "$CAND/final.pt" \
      --plants p50:33 p50:35 --vcmd 4 7 9 11 --delay 0 20 30 --workers "$W" > "$EVAL/dash.log" 2>&1 \
      || note "dash: EXIT NONZERO (see $EVAL/dash.log)"
  note "dash: table (also in dash.log):"
  sed -n '/^TABLE/,$p' "$EVAL/dash.log" >> "$SUM" || true
fi

if want env; then
  $PY -W ignore diag/envelope.py --out "$EVAL/env" --policy "$CAND/final.pt" --workers "$W" > "$EVAL/env.log" 2>&1 \
      || note "env: EXIT NONZERO (see $EVAL/env.log)"
  note "env: table (also in env.log):"
  sed -n '/^TABLE/,$p' "$EVAL/env.log" >> "$SUM" || true
fi

if want gates; then
  [ ${#BENCH_DIRS[@]} -gt 0 ] || die "gates needs bench dirs in this run"
  $PY -W ignore diag/gates.py --bench "${BENCH_DIRS[@]}" --dash "$EVAL/dash" --env "$EVAL/env" > "$EVAL/gates.txt" 2>&1 || true
  verdict=$(grep -E '^VERDICT:' "$EVAL/gates.txt" || echo "VERDICT: missing (see gates.txt)")
  note "gates: $verdict"
fi

note "[eval] done: $SUM"
