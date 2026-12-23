#!/usr/bin/env bash
# usage: ROOT=<training root> launch_run.sh NAME WARM ARGSFILE ENVS ITERS "EXTRA_ARGS" KEY=VAL ...
# Runs bundle/code/${SCRIPT:-train_sf.py} in its own work copy under $ROOT/work_<NAME>; log in $ROOT/logs/NAME.log
set -e; R=${ROOT:?set ROOT}; cd "$R"; NAME=$1 WARM=$2 ARGSF=$3 ENVS=$4 ITERS=$5 EXTRA=$6; shift 6
W=$R/work_$NAME; rm -rf $W; cp -r bundle/code $W; mkdir -p logs out/$NAME; ln -sfn $R/out/$NAME $W/runs
ARGS=$(python3 - "$ARGSF" <<'P'
import shlex,sys
t=shlex.split(open(sys.argv[1]).read()); k=[]; s=False
for x in t:
    if s: s=False; continue
    if x in ("--run_name","--warm_start","--num_envs","--save_interval","--max_iter"): s=True; continue
    k.append(x)
print(" ".join(shlex.quote(x) for x in k))
P
)
env "$@" TEACHER_SRC=$W TEACHER_PKG=rlpkg PYTHONUNBUFFERED=1 MUJOCO_GL=egl \
  bash -c "cd $W && exec ${PY:-python3} ${SCRIPT:-train_sf.py} --run_name $NAME --warm_start $R/bundle/$WARM --num_envs $ENVS --save_interval 50 --max_iter $ITERS $ARGS $EXTRA" > logs/$NAME.log 2>&1
