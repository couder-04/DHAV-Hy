#!/usr/bin/env bash
# build_chain.sh ROLL MID_LIGHT MID_HEAVY SPRINT LATERAL OUT : compose the gear chain (everything except the stair layer)
# Each net argument is a folder with final.pt + deploy.yaml. Order of the layers (inner -> outer):
#   gear_switch_load (roll <-> mid at 3.2 / 2.8 m/s, standstill load detect, brake downshift hold)
#   -> gear_rough (mid <-> sprint at 8 / 7 m/s, only on smooth ground) -> slew + lateral/turn gear
#   -> guard2 (roughness speed cap, immediate brake) -> yaw kit v3 (standstill gyro/tilt calibration, heading hold)
#   -> payload_cap -> pitch_ff -> push_step2 ; deploy.yaml = components/base_deploy.yaml
# Settings are the ones used for the submitted file; local python from ../sim/local.env.
set -eo pipefail
B="$(cd "$(dirname "$0")" && pwd)"; R="$(cd "$B/.." && pwd)"
set -a; source "$R/sim/local.env"; set +a; export OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""; N="nice -n 10"
ROLL=$1; MIDL=$2; MIDH=$3; SPR=$4; LAT=$5; O=$6; mkdir -p "$O/c"
$N "$PY" "$B/gear_switch_load.py" "$ROLL" "$MIDL" "$MIDH" "$O/c/g_rm" \
  --v_up 3.2 --v_dn 2.8 --n_up 3 --fade 10 --thr 0.210 --brake_hold_s 1.2 --brake_min_s 0.35 > /dev/null
$N "$PY" "$B/build_gear_rough.py" "$O/c/g_rm" "$SPR" "$O/c/g_all" \
  --v_up 8.0 --v_dn 7.0 --n_up 3 --fade 10 --r_on 1.1 --r_off 0.7 --t_smooth 1.0 --wy_n 4.2 > /dev/null 2>&1
$N "$PY" "$B/build_sm9_t.py" "$O/c/g_all" "$O/c/g_sm" --slew_max 8 \
  --lat "$LAT" --latargs "--turn_vx 2.5 --enter_v 2.6 --spin_gain 1.6" > /dev/null 2>&1
$N "$PY" "$B/guard2.py" "$O/c/g_sm" "$O/c/g_guard" dec=8 cap_dec=6 lock_on=99 mid_hold_v=3.2 mid_hold_s=0.6 > /dev/null
$N "$PY" "$B/build_yaw3.py" "$O/c/g_guard/final.pt" "$O/c/g_yaw.pt" \
  --no-spin --psi-max 0.35 --deadband 0.08 --kp 5 --ki 2.0 --hold-max 2.0 > /dev/null 2>&1
mkdir -p "$O/c/s2"; cp "$O/c/g_yaw.pt" "$O/c/s2/final.pt"; cp "$O/c/g_guard/deploy.yaml" "$O/c/s2/deploy.yaml"
$N "$PY" "$B/payload_cap.py" "$O/c/s2" "$O/c/s3" --thr 0.210 --v_heavy 7.0 > /dev/null
$N "$PY" "$B/pitch_ff.py" "$O/c/s3" "$O/c/s4" --k 8 --lim 0.6 --db 0.05 --t_sign -1 --c_sign 1 --sgn_g -1 --v_max 6 > /dev/null
$N "$PY" "$B/push_step2.py" "$O/c/s4" "$O" > /dev/null
cp "$R/components/base_deploy.yaml" "$O/deploy.yaml"
echo "built $O"
