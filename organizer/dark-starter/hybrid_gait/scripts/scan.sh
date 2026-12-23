#!/bin/bash
# T19 phase 1: heading-hold gain scan on BTs3. CPU, one pool at a time. Selection seeds 0-1; gate course NOT used.
W="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$W"; source local.env
A="$W/../experiments/T18_symmetry-yaw-stop/audit_16nov/eval_reset"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=teacher_src:.
L=runs/t19/scan.log
for k in 0.5 1.0 2.0; do for i in 0.0 0.25 0.5; do
  O=runs/t19/h0/k${k}_i${i}; mkdir -p $O
  $PY teacher_src/scripts/export_gait.py runs/t18/ck/t18_BTs3/model_499.pt --out $O/export --yaw-k $k --yaw-i $i > $O/export.log 2>&1 || { echo "[$(date +%T)] k$k i$i export FAILED" >> $L; continue; }
  PYTHONPATH=. RESET=1 nice -n 5 $PY "$A/probes_reset.py" --policy $O/export/final.pt --tests FGH --seeds 0,1 --workers 10 --out $O/probes > $O/probes.log 2>&1
  echo "[$(date +%T)] k$k i$i probes exit $?" >> $L
done; done
echo "[$(date +%T)] SCAN DONE" >> $L
