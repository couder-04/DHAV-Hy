#!/usr/bin/env bash
# Screen used for the model card. usage: ROOT=<harness root> screen.sh TAG [TAG...]  (policy at $ROOT/sf28/pol/TAG/final.pt)
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
PY=${PY:-python3}
W=${ROOT:?set ROOT to the folder holding the evaluation harness}
OUT=$W/screen_results
mkdir -p "$OUT/gate6" "$OUT/dash100" "$OUT/orgbat"
cd "$W"
for t in "$@"; do
  rm -f "$W/screen_$t.done"
  POL="$W/sf28/pol/$t/final.pt"
  echo "[$t] gate6 $(date -u +%H:%M:%S)"
  $PY sf28/stress/gate6_s2r_launch.py --policy "$POL" --tag "$t" --out-dir "$OUT/gate6" --workers ${WK:-32}
  echo "[$t] dash100 $(date -u +%H:%M:%S)"
  $PY sf28/orgbat/accel.py --policy "$POL" --label "${t}_ideal" --out-dir "$OUT/dash100" --workers ${WK:-32} --surfaces flat_mu1.0 --cmds 11 --seeds 0 1 2 3 10 11 12 13 --duration 20 --cmd-ramp-s 0 --action-delay-steps 0 --obs-delay-steps 0
  $PY sf28/orgbat/accel.py --policy "$POL" --label "${t}_org"   --out-dir "$OUT/dash100" --workers ${WK:-32} --surfaces flat_mu1.0 --cmds 11 --seeds 0 1 2 3 10 11 12 13 --duration 20 --cmd-ramp-s 1.5 --action-delay-steps 0 --obs-delay-steps 0
  $PY sf28/orgbat/accel.py --policy "$POL" --label "${t}_real2" --out-dir "$OUT/dash100" --workers ${WK:-32} --surfaces flat_mu1.0 flat_mu0.5 soft_ground small_bumps --cmds 11 --seeds 0 1 2 3 10 11 12 13 --duration 25 --cmd-ramp-s 1.5 --action-delay-steps 1 --obs-delay-steps 0
  echo "[$t] orgbat V3/V4 $(date -u +%H:%M:%S)"
  $PY sf28/orgbat/orgbat.py --policy "$POL" --label "${t}_V3" --workers ${WK:-30} --cmd-ramp-s 1.5 --ramp-friction 0.6 --action-delay-steps 0
  $PY sf28/orgbat/orgbat.py --policy "$POL" --label "${t}_V4" --workers ${WK:-30} --cmd-ramp-s 1.5 --ramp-friction 0.6 --action-delay-steps 1
  cp sf28/orgbat/results/${t}_V{3,4}.{csv,md} "$OUT/orgbat/"
  echo "DONE $(date -u +%H:%M:%S)" > "$W/screen_$t.done"
done
echo "[SCREEN R3 DONE] $(date -u +%H:%M:%S)"
