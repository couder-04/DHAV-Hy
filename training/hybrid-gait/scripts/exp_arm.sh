#!/bin/bash
# export a T18 arm exactly as eval_t18.sh does, optional hold.  usage: exp_arm.sh <arm e.g. B3> <ckpt> <outdir> [yaw_k yaw_i]
set -u
W="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$W"; source local.env
arm=$1; CK=$(readlink -f "$2"); O=$(readlink -m "$3"); shift 3
HS="DARK_TRACK_KREL=0.15 DARK_ATCAP=0.2 DARK_ATCAP_BAND=0.6 DARK_TRACK_Y_K=1.0 DARK_TRACK_Y_MAX=0.5 DARK_STRAFE_FRAC=0.15"
export CUDA_VISIBLE_DEVICES=""
( export $HS DARK_ROTARY=2; source t15_env.sh; cd teacher_src
  if [ $# -ge 2 ]; then $PY "${EXPORT_SCRIPT:-scripts/export_gait.py}" "$CK" --out "$O" --yaw-k $1 --yaw-i $2; else $PY "${EXPORT_SCRIPT:-scripts/export_gait.py}" "$CK" --out "$O"; fi ) > "$O.log" 2>&1
echo "exit $? -> $O"
