#!/bin/bash
W="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$W"; source local.env
A="$W/../experiments/T18_symmetry-yaw-stop/audit_16nov/eval_reset"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=.
for v in B3s2_hold B3s7_hold BTs3_hold B3s2_plain B3s7_plain BTs3_plain; do
  ( RESET=0 $PY "$A/probes_reset.py" --policy runs/t19/arms/$v/final.pt --tests GI --seeds 0,1,2 --workers 1 --out runs/t19/arms/$v/floor > runs/t19/arms/$v/floor.log 2>&1
    echo "$v done $?" >> runs/t19/floor.log ) &
done
wait; echo FLOOR DONE >> runs/t19/floor.log
