#!/usr/bin/env bash
# train_final_stages.sh STAGE : re-run the last training stages of the two trained gears of the submitted policy.
#   R7   roll gear     300 it, warm start checkpoints/R6b_499.pt       -> unified_p50/runs/sf_R7/model_299.pt
#   L22  mid gear      300 it, warm start checkpoints/L13b_kg_499.pt   -> unified_p50/runs/sf_L22/model_299.pt
#   L23  mid gear      300 it, warm start checkpoints/L22_299.pt       -> unified_p50/runs/sf_L23/model_299.pt
#        (use unified_p50/runs/sf_L22/model_299.pt instead to chain from your own L22)
# Needs: sim/local.env with PY, ORG_STARTER, ORG_ROBOT_TAG, TEACHER_PKG, and `python3 make_teacher_src.py` run once.
# PPO is not bit-reproducible on GPU: expect a statistically similar net, not the same weights. The exact nets
# are in checkpoints/ (R7_299, L22_299, L23_299); export_gear.sh turns a checkpoint into a component folder.
set -euo pipefail
T="$(cd "$(dirname "$0")" && pwd)"; C="$T/checkpoints"; A="$T/args"
common() { export SF_WHEEL_DELAY=1 SF_GYRO_WALK=0.00002 SF_PAYLOAD_P=0.5 SF_PAYLOAD_KG="5,12" SF_YIELD_W=3 SF_PUSH_DURING_STRAFE=0.5; }
case "${1:-}" in
  R7)   # exact: these are the values the run was launched with
        common; export SF_SW_STOP_P=0.35 SF_SW_REV_P=0.25 SF_REV_MAX=1.5 SF_CURR_STRIKE=0.15 SF_CURR_BACK_STRIKE=0.30
        export SF_YAW_EMA_W=3.0 SF_YAW_EMA_VMIN=-1 SF_YAW_EMA_STD=0.12
        exec "$T/sf/launch_sf.sh" sf_R7 "$C/R6b_499.pt" "$A/args_sfR7.txt" ;;
  L22)  # yaw-EMA, payload, yield, push-while-strafing and wheel delay are confirmed by the saved run config;
        # the stop / lane-driver / gyro-walk values are from the run notes (the trainer does not record them)
        common; export SF_SW_STOP_P=0.35 SF_LANE_DRIVER=0.5 SF_YAW_EMA_W=3.5 SF_YAW_EMA_VMIN=2.5 SF_YAW_EMA_STD=0.12
        exec "$T/sf/launch_sf.sh" sf_L22 "$C/L13b_kg_499.pt" "$A/args_sfL22.txt" ;;
  L23)  common; export SF_SW_STOP_P=0.35 SF_LANE_DRIVER=0.5 SF_YAW_EMA_W=5.0 SF_YAW_EMA_VMIN=2.5 SF_YAW_EMA_STD=0.15
        exec "$T/sf/launch_sf.sh" sf_L23 "${WARM:-$C/L22_299.pt}" "$A/args_sfL23.txt" ;;
  *) echo "usage: $0 R7|L22|L23"; exit 1 ;;
esac
