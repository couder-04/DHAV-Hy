#!/bin/bash
# DAgger run that produced submission/final.pt (round 8 of this run).
# One GPU. Student starts from the submitted policy of the main repo (weights/init_student.pt);
# teacher is weights/teacher_v6C.pt (built with make_teacher6.py, variant C).
#
# Needs:
#   SIM_REPO     checkout of the evaluator code (sim2sim script, motor model, robot assets)
#   SUITE_REPO   checkout of the test suite (scenarios used as extra training data and for --evalbox)
#   PY           python with torch + mujoco
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK:-$HERE/run}; mkdir -p $WORK/student $WORK/teacher $WORK/tmp
cp $HERE/weights/teacher_v6C.pt $WORK/teacher/final.pt;  cp $HERE/../submission/deploy.yaml $WORK/teacher/deploy.yaml
cp $HERE/../submission/final.pt $WORK/student/final.pt;  cp $HERE/../submission/deploy.yaml $WORK/student/deploy.yaml
export MUJOCO_GL=egl OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 TMPDIR=$WORK/tmp SIM_REPO SUITE_REPO \
  DHAV_ASSETS_DIR=${DHAV_ASSETS_DIR:-$SIM_REPO/assets/dhav1w} \
  RAND_FRICTION=1 TORQUE_MODE=run SMOOTH_W=1.5 BRAKE_W=2 SWEEP_W=4 CORE_REPS=1 SWITCH_DATA=1 SWITCH_REPS=3 \
  SUITE_VX_MAX=7.0 SUITE_VY_MAX=0.5 SUITE_WZ_MAX=0.5 SUITE_MRS=3.5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $WORK
PYTHONPATH=$HERE:$SUITE_REPO ${PY:-python} -m fast_aux.train_dagger \
  --teacher teacher/final.pt --student student/final.pt --resume $HERE/weights/init_student.pt --start-round 1 --rounds 9 \
  --integ-dim 0 --evalbox --evalbox-weight 2.0 --torque-w 1.0 --workers 22 --eval-workers 22 \
  --batch-size 0 --gpu-gb 70 --budget-min ${BUDGET:-520} --eval-reserve-min 4 \
  --work-dir runs/dagger --out-dir runs/best
