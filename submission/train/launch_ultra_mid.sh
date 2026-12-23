#!/usr/bin/env bash
# ULTRA MID: long warm-start fine-tune of the MID gallop expert (2.2-7.5 m/s) aimed at the measured failure mode:
# 12/14 bench falls and 11/13 SC runs of V5_MID100_WTX happen in MID at 2-4.4 m/s right after a HIP-site push on
# Monte-Carlo medium worlds (bumps, slope/side slope, payload, weak legs, 15-28 ms delay).
# Changes vs launch_neon_mid.sh (NEON_MID_HIP150 / REALHIP150):
#   * hip/com/trunk sites 0.60/0.20/0.20 (REALHIP had com 0.00 because SF_PUSH_HIP_P=0.9 clamps com_p to 0)
#   * 120-260 N, 0.08-0.12 s, direction 50 % lateral / 50 % uniform (bench MC uses uniform angle)
#   * downward component on 25 % of pushes (bench harsh: fz = -0.35 |F|)
#   * slip (SF_SLIP_W), time-to-contact (SF_TTC_W) and calf hard-stop (SF_KNEE_GUARD_W/STOP_K) terms
#   * weaker legs (motor strength 0.75-1.05), obs delay 0-20 ms, payload CoM x/y +-5 cm, z 2-14 cm
#   * terrain mix weighted to bumps/slopes, yield window 0.8 s keep 0.5, kl_anchor 0.05, 1000 iterations
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TRAIN_DIR="${TRAIN_DIR:-$REPO_ROOT/train/mid_ws/training_envs}"
PY="${PY:-python3}"
WARM="${WARM:?set WARM to a MID checkpoint}"
RUN="${RUN:-ULTRA_MID_A}"
NENV="${NENV:-8192}"
ITERS="${ITERS:-1000}"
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

MID_ENV=(
  SF_STD_SCHED=0.14,0.12,0.10,1000 SF_ENT_END=0.0005
  SF_DEFICIT_W=4.0 SF_DEFICIT_CMD=3.0 SF_DEFICIT_PITCH=0.20
  SF_PAYLOAD_P=0.50 SF_PAYLOAD_KG=0,10 SF_PAYLOAD_DX=-0.05,0.05 SF_PAYLOAD_DY=-0.05,0.05
  SF_PAYLOAD_DZ=0.02,0.14 SF_PAYLOAD_INERTIA=0.01
  SF_MOTOR_STRENGTH=0.75,1.05 SF_OBS_DELAY=0.0,20.0
  SF_MK9_PUSH=1 SF_PUSH_HIP_P=0.60 SF_PUSH_DOWN_P=0.25 SF_PUSH_DOWN_FRAC=0.35 SF_PUSH_BURST_P=0.15
  SF_YIELD_W=3 SF_PUSH_DURING_STRAFE=0.5
  SF_SLIP_W=5.0 SF_SLIP_V=1.4 SF_SLIP_S=0.8
  SF_TTC_W=10.0 SF_TTC_TAU=0.05
  SF_KNEE_GUARD_W=1.0 SF_KNEE_VLIM=14.0 SF_KNEE_STOP_K=20.0 SF_KNEE_STOP_Q=-2.45
  SF_SW_STOP_P=0.45 SF_YAW_EMA_W=4.5 SF_YAW_EMA_STD=0.15 SF_YAW_EMA_VMIN=2.5
  SF_LANE_DRIVER=0.5 SF_LANE_VMIN=2.0
)

TERRAINS='{"flat":0.20,"grass":0.15,"bumps5":0.30,"slope5":0.15,"wave":0.10,"obstacles10":0.10}'

MID_ARGS=(
  --run_name "$RUN" --warm_start "$WARM" --num_envs "$NENV" --lr 3e-5
  --max_iter "$ITERS" --save_interval 50
  --fresh_critic --critic_warmup 20 --init_std_override 0.14 --kl_anchor 0.05
  --xmin 2.2 --xmax 7.5 --vy 0.4 --wz 1.0 --atcap 0.45 --standing 0.0
  --stop_prob 0.20 --stop_frac 0.35 --turn_lane 0.30 --strafe_lane 0.15 --cmd_switch_p 0.50
  --s2r_dr --s2r_mix 0.10,0.25,0.35,0.30 --s2r_ramp_iters 20 --s2r_ramp_start 0.85
  --wheel_vel_ramp 34.0,32.5,35.5,38.0,1 --priv_critic --sym_loss 2.0
  --terrains "$TERRAINS" --edge_margin 4.0
  --fpush 120,260 --fpush_dur 0.08,0.12 --fpush_cool 1.5,3.0 --fpush_side 0.5
  --yield_s 0.8 --yield_keep 0.5 --delay_max_ms 30 --mu_min 0.35
  --still_v 0.0 --still_w 0.0 --still_pose 0 --still_roll 0 --roll_band 0.0 --contact4_w 0.0
  --pitch_rate_w 0.6 --over_w 2.0 --lr_sync_w 2.0
  --mid_lo 2.2 --mid_hi 7.5 --mid_track_w 14.0 --bonus_v0 3.5 --bonus_w 8.0
  --hip_vel_w 0.22 --hip_low_mult 3.0 --calf_res_v 9.5 --calf_res_w 0.25
  --hip_splay_w 30 --hip_splay_q 0.06 --splay_q_high 0.12 --splay_relax 0.30
  --lat_vel_w 3.0 --roll_w 10.5 --strafe_w 3.0 --heading_drift_w 3.5 --heading_drift_k 10.0
  --lat_acc_max 4.0 --launch_acc 5.0
  --rp directional_progress.cap_to_command=1
  --rw launch_pitch=-8.0 --rw base_height=-3.0 --rw flat_orientation=-3.0 --rw ang_vel_xy=-0.2
  --rw brake_pitch=-12.0 --rw self_collisions=-80.0
  --rp self_collisions.force_threshold=1.0
)

cd "$TRAIN_DIR"
echo "[ultra_mid] run=$RUN nenv=$NENV iters=$ITERS warm=$WARM train_dir=$TRAIN_DIR log=$LOG" | tee "$LOG"
env "${COMMON_ENV[@]}" "${MID_ENV[@]}" "$PY" -u "$TRAIN_DIR/train_sf.py" "${MID_ARGS[@]}" "$@" 2>&1 | tee -a "$LOG"
