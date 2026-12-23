# Reward terms and weights (sprint/constants.py, then cfg_h100.json, recovery_plan.py and final_plan.py overrides)

| term | weight |
|---|---|
| track_vx | 2.5 |
| speed | 10.0 |
| track_vy | 1.0 |
| track_wz | 2.0 |
| yaw_rate_zero | -5.0 |
| heading_drift | -8.0 |
| lateral_drift | -3.0 |
| wheel_target_diff | -2.0 |
| lin_vel_z | -2.0 |
| ang_vel_xy | -0.05 |
| orientation | -5.0 |
| base_height | 0.5 |
| stand_still | -1.0 |
| stop_motion | -0.25 |
| brake_pitch | -2.0 |
| driver_track | 6.0 |
| joint_limits | -10.0 |
| action_rate | -0.01 |
| action_smooth | -0.005 |
| leg_torques | -2.0e-5 |
| energy | -1.0e-4 |
| stance_slip | -0.05 |
| touchdown | -0.5 |
| stride_gear | 0.5 |
| contact_sched | 1.0 |
| abad_mirror | -1.0 |
| sat_run | -0.02 |
| torque_sat | -1.0 |
| cross_leg_clearance | -5.0 |
| termination | -4.0 |
