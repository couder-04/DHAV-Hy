#!/usr/bin/env bash
# ULTRA HIGH: long fine-tune of the HIGH TCN sprint expert against hip-site pushes on bench-like worlds.
# Envelope (shipped): 150 N hip pushes fail 25-35 % in HIGH, 250 N 84-97 %. Sites hip/com/trunk 0.6/0.2/0.2,
# 100-240 N, 50 % lateral, 25 % downward; payload x/y +-5 cm; motor 0.75-1.05; obs delay 0-20 ms; 800 iters.
# Optional SF_YIELD_HIP passes through from the caller (hip style terms relaxed in the push window).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TRAIN_DIR="${TRAIN_DIR:-$REPO_ROOT/train/high_ws/training_envs}"
PY="${PY:-python3}"
WARM="${WARM:?set WARM to a HIGH checkpoint, e.g. one from checkpoints/lineage/}"
RUN="${RUN:-ULTRA_HIGH_A}"
NENV="${NENV:-8192}"
ITERS="${ITERS:-800}"
LOGDIR="${LOGDIR:-$REPO_ROOT/logs/train/ultra}"
LOG="$LOGDIR/${RUN}.log"
mkdir -p "$LOGDIR"

COMMON_ENV=(
  MUJOCO_GL=egl PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  TEACHER_SRC="$TRAIN_DIR" TEACHER_PKG=rlpkg
  SF_MINI_BATCHES=16 SF_LR_SCHEDULE=fixed SF_SELF_COLLIDE=1 SF_WHEEL_DELAY=1
  RLX_FIELD_CONTACT=1 SF_ASSERT_CONTACT6=1 SF_SOLREF_RANGE=0.01,0.03
)

HIGH_ENV=(
  SF_STD_SCHED=0.14,0.12,0.10,800 SF_ENT_END=0.0005
  SF_PAYLOAD_P=0.35 SF_PAYLOAD_KG=0,7 SF_PAYLOAD_DX=-0.05,0.05 SF_PAYLOAD_DY=-0.05,0.05 SF_PAYLOAD_DZ=0.02,0.14
  SF_MOTOR_STRENGTH=0.75,1.05 SF_OBS_DELAY=0.0,20.0
  SF_CLAMP_STD=0.16 SF_SW_STOP_P=0.50
  SF_MK9_PUSH=1 SF_PUSH_HIP_P=0.60 SF_PUSH_DOWN_P=0.25 SF_PUSH_DOWN_FRAC=0.35 SF_PUSH_BURST_P=0.10 SF_YIELD_W=2
  SF_KNEE_GUARD_W=1.0 SF_KNEE_VLIM=16.0 SF_KNEE_STOP_K=20.0 SF_KNEE_STOP_Q=-2.45
  SF_TTC_W=4.0 SF_TTC_TAU=0.05
  SF_SLIP_W=6.0 SF_SLIP_V=1.4 SF_SLIP_S=0.8
)

TERRAINS='{"flat":0.45,"grass":0.20,"bumps5":0.20,"slope5":0.15}'

HIGH_ARGS=(
  --tcn --tcn_freeze_trunk 0
  --run_name "$RUN" --warm_start "$WARM" --num_envs "$NENV" --lr 3e-5
  --max_iter "$ITERS" --save_interval 50
  --fresh_critic --critic_warmup 20 --init_std_override 0.14 --kl_anchor 0.05
  --s2r_dr --s2r_mix 0.15,0.35,0.35,0.15 --s2r_ramp_iters 20 --s2r_ramp_start 0.85
  --wheel_vel_ramp 34.0,32.5,35.5,38.0,1 --priv_critic
  --terrains "$TERRAINS" --edge_margin 4.0
  --xmin 5.5 --xmax 11.5 --atcap 0.9 --standing 0.0
  --stop_prob 0.10 --stop_frac 0.30 --vy 0.1 --wz 0.3
  --fpush 100,240 --fpush_dur 0.08,0.12 --fpush_cool 1.5,3.5 --fpush_side 0.5
  --yield_s 0.8 --yield_keep 0.5
  --bonus_v0 5.0 --bonus_w 8.0 --track_x_w 2.5
  --hip_vel_w 0.06 --hip_act_w 0.02 --calf_res_v 11.2 --calf_res_w 0.25 --calf_stance_only
  --roll_rate_w 0.3 --lat_vel_w 1.0 --lat_acc_w 5 --roll_w 10.5 --roll_wall_w 0.5 --strafe_w 0.5
  --rw touchdown_slip_braking=-8.0 --rw stance_retract_vel=7.0
  --push_vel_xy 0.3 --prespin_swing_only --retract_target 18
  --fk_sc_term 0.18 --rp sagittal_ipsilateral_clearance.d_safe=0.21
  --rw track_ang_vel_z=5.0 --rw x_lane=-5.0 --mu_min 0.45 --delay_max_ms 30
  --rw smoothness=-0.008 --rw action_rate=-0.002 --rw self_collisions=-80.0
  --heading_drift_w 10.0 --heading_drift_k 10.0 --sym_loss 1.5
  --lat_acc_max 4.0 --cmd_switch_p 0.55 --rw brake_pitch=-12.0
  --rp self_collisions.force_threshold=1.0
)

cd "$TRAIN_DIR"
echo "[ultra_high] run=$RUN nenv=$NENV iters=$ITERS warm=$WARM log=$LOG" | tee "$LOG"
env "${COMMON_ENV[@]}" "${HIGH_ENV[@]}" "$PY" -u "$TRAIN_DIR/train_tcn.py" "${HIGH_ARGS[@]}" "$@" 2>&1 | tee -a "$LOG"
