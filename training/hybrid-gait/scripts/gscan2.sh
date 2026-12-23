#!/bin/bash
# usage: gscan2.sh <tag> "name|k=v,k=v" ...   (B3s2 + hold + remap 6->6.5, dash at cmd 6.0, 2 consecutive runs x 2 drivers)
W="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$W"; source local.env
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=.
tag=$1; shift
for c in "$@"; do ( n=${c%%|*}; ov=${c#*|}; D=runs/t19/gs2/$tag/$n; mkdir -p $D
  T19_CMD_LO=5.0 T19_CMD_K=1.5 T19_OV="$ov" EXPORT_SCRIPT="$W/runs/t19/export_gait_cmd.py" runs/t19/exp_arm.sh B3 runs/t18/ck/t18_B3s2/model_499.pt $D/e 1.0 0.25 > /dev/null 2>&1
  r=$($PY runs/t19/dash_cmd.py $D/e/final.pt 6.0 2 2>&1 | grep "cmd 6.0" | sed 's/^e cmd 6.0 //')
  echo "$n [$ov] $r" ) & 
  while [ $(jobs -r | wc -l) -ge 8 ]; do sleep 2; done
done; wait
