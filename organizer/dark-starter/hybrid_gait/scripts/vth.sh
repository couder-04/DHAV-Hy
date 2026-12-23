#!/bin/bash
# T19 phase 1b: engage the heading hold only after v_ref exceeds a threshold (private copies; live tree untouched).
W="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$W"; source local.env
A="$W/../experiments/T18_symmetry-yaw-stop/audit_16nov/eval_reset"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH=teacher_src:.
L=runs/t19/vth.log; mkdir -p runs/t19/vth
for th in 2.0 3.0 4.0; do
  D=runs/t19/vth/v$th; mkdir -p $D
  sed "s/v_ref > 0.5)/v_ref > $th)/" teacher_src/${TEACHER_PKG}/mjlab/gait/cpg.py > $D/cpg.py
  grep -c "v_ref > $th)" $D/cpg.py >> $L
  sed -e "s#^ROOT = .*#ROOT = Path(\"$W/teacher_src\")#" -e "s#ROOT / \"${TEACHER_PKG}/mjlab/gait/cpg.py\"#Path(\"$W/$D/cpg.py\")#" teacher_src/scripts/export_gait.py > $D/export_gait.py
  $PY $D/export_gait.py runs/t18/ck/t18_BTs3/model_499.pt --out $D/export --yaw-k 1.0 --yaw-i 0.25 > $D/export.log 2>&1 || { echo "v$th export FAILED" >> $L; continue; }
  PYTHONPATH=. RESET=1 nice -n 5 $PY "$A/probes_reset.py" --policy $D/export/final.pt --tests FGH --seeds 0 --workers 10 --out $D/probes > $D/probes.log 2>&1
  echo "[$(date +%T)] v$th done" >> $L
done; echo "VTH DONE" >> $L
