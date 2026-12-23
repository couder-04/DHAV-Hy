#!/bin/bash
# T19 phase 0: skills matrix, one network at a time, policy reset on, organisers' physics. CPU only.
W="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$W"; source local.env
A="$W/../experiments/T18_symmetry-yaw-stop/audit_16nov/eval_reset"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=.
L=runs/t19/phase0.log
for n in sprint safe; do
  P=runs/t19/$n/final.pt; O=runs/t19/$n
  echo "[$(date +%T)] $n probes start" >> $L
  RESET=1 nice -n 5 $PY "$A/probes_reset.py" --policy $P --tests ABCDFGHIJL --seeds 0 --workers 10 --out $O/probes > $O/probes.log 2>&1
  echo "[$(date +%T)] $n probes exit $?" >> $L
  nice -n 5 $PY "$A/wrap.py" "$A/launch_guard.py" $P $O/launch.json > $O/launch.log 2>&1; echo "[$(date +%T)] $n launch exit $?" >> $L
  nice -n 5 $PY "$A/wrap.py" "$A/turnstop_guard.py" $P $O/turnstop.json > $O/turnstop.log 2>&1; echo "[$(date +%T)] $n turnstop exit $?" >> $L
done
echo "[$(date +%T)] PHASE0 DONE" >> $L
