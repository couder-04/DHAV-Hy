"""Training settings for the single-network recipe: the recovery plan, plus a lane-keeping driver in sprint episodes, distillation of the low-speed
network below 4.02 m/s, and no lane termination (the driver, or the human on the transmitter, keeps the lane)."""
from recovery_plan import config as _recovery_config


def config(checkpoint, stage):
    c = _recovery_config(checkpoint, stage)
    c.update(SPRINT_LANE_HALF_WIDTH=0.0,                 # a hard lane cut-off ended half the episodes and stopped learning
             FRICTION_RANGE=[0.45, 1.0],                 # grass 0.6 and marble 0.4 on the farm courses
             CRR_ZERO_PROB=0.8,                          # the suite has no rolling resistance: stops are practised at its speeds
             SPRINT_DRIVER_PROB=0.6, DRIVER_WANDER=1.5,  # turn commands at sprint speed, the way the farm driver sends them
             DISTILL_COEF=(1.0, 0.7, 0.5)[stage], DISTILL_V_MAX=4.02, DISTILL2_COEF=(1.0, 0.7, 0.5)[stage], DISTILL_FLOOR_FRAC=0.4,
             DISTILL_ACTUAL_MAX=4.5, DISTILL_ADV_THRESHOLD=0.25,   # copy the low gear only where the robot really is slow and RL has found nothing better
             WHEEL_BRAKE_LIMIT=0.2,                      # braking cannot ask for more than about 5.6 rad/s below the wheel speed: 5.7 m/s^2, under the 7.5 pitch-over limit
             PUSH_FORCE_Y=[0.0, 1.0])
    c["REWARD_WEIGHTS"].update(brake_pitch=-4.0, driver_track=8.0, heading_drift=-16.0, lateral_drift=-8.0, yaw_rate_zero=-10.0, abad_mirror=-2.0)
    import os
    VARIANTS = {   # one change per run, so the runs can be compared; everything else is the recipe above
        'ctrl':  {},
        'turn':  {'SPRINT_DRIVER_PROB': 0.9, 'DRIVER_WANDER': 2.0, '_reward': {'driver_track': 14.0}},   # push turn-following at speed
        'lane':  {'SPRINT_LANE_HALF_WIDTH': 2.4},                                                       # lane cut-off back on: tests the critic-error suspect
        'nodrv': {'SPRINT_DRIVER_PROB': 0.0, '_reward': {'driver_track': 0.0}},                         # no driver: clean ablation of the other suspect
    }
    name = os.environ.get('VARIANT', '').strip()
    if name:
        ov = dict(VARIANTS[name])
        c["REWARD_WEIGHTS"].update(ov.pop('_reward', {}))
        c.update(ov)
        c["_variant"] = name
    # ---------------- v2: continue job 1103 and fix what it measured ----------------
    # 1103 never turned (yaw 0.08 for 0.5 commanded at 6 m/s, 0.00 at a standstill), its stride wheel law ignored the speed
    # command (4 commanded gave 5.8), it never met stairs above 2.2 m/s, and its judge kept a checkpoint that crossed 0 of 8 dashes.
    if os.environ.get('PLAN', 'v2') == 'v2':
        st = max(1, stage)                                   # v2 runs stages 1 and 2 only (1103 already did stage 0)
        # The blend speeds v_on / v_full stay the checkpoint's: alpha is computed from the WHEEL RIM speed, and the trained gait
        # cruises at a rim speed of about 2.8 m/s. A wider blend (tried: 2.5-4.4) pins alpha near 0.5 and the top speed at 3.5 m/s.
        # speed_cap stays off: measured on 1103's network it cut full-stick speed from 5.97 to 4.10 m/s. Yaw gain 8 alone keeps
        # 5.95 m/s and raises the open-loop turn at 6.5 m/s from 0.09 to 0.14 rad/s (training is what has to raise it further).
        c['GAIT'] = dict(c['GAIT'], k_yaw=float(os.environ.get('K_YAW', '8.0')), speed_cap=0.0)
        c.update(TRACK_WZ_STD=0.35,                          # a sharper reward for following the turn command
                 SPRINT_DRIVER_PROB=0.75, DRIVER_WANDER=2.0, # more turn commands at sprint speed, from the lane-keeping driver
                 SPRINT_YAW_PROB=0.35, SPRINT_YAW=0.5,        # and plain turn commands during dashes
                 YAW_ZERO_PROB=0.3, WZ_RANGE=1.2,             # and at low speed
                 SPRINT_FLAT_PROB=(0.40, 0.30)[st - 1], SPRINT_CURB_PROB=0.15, CURB_LEVEL_MAX=(6, 9)[st - 1],
                 SPRINT_FIELD_PROB=(0.15, 0.20)[st - 1], SPRINT_FIELD_LEVEL_MAX=(5, 9)[st - 1],   # outdoor clutter at dash speed
                 SPRINT_STEPS_PROB=(0.15, 0.20)[st - 1], SPRINT_STEPS_LEVEL_MAX=(4, 9)[st - 1],      # stairs at dash speed: 3-7 cm, then 3-12 cm
                 SPRINT_BUMPS_PROB=0.10, SPRINT_BUMPS_LEVEL_MAX=(6, 9)[st - 1],
                 SPRINT_STAIR_CMD_MAX=(5.0, 6.5)[st - 1], STAIR_COMMAND_MAX=3.0,
                 DISTILL_COEF=(0.3, 0.2)[st - 1], DISTILL2_COEF=(0.5, 0.4)[st - 1],   # the teachers never turned: pull less
                 LR_MAX=4e-5)
        # robustness: the recovery recipe had switched randomization nearly off (pushes 0-1 N, no command delay, 60% nominal
        # physics, motors/gains/voltage within 5%, no payload, small sensor noise). Back on: moderate in stage 1, wide in stage 2.
        c.update(NOMINAL_ENV_PROB=(0.3, 0.2)[st - 1],
                 MOTOR_STRENGTH_RANGE=([0.90, 1.03], [0.85, 1.05])[st - 1], GAIN_SCALE_RANGE=([0.90, 1.10], [0.85, 1.15])[st - 1],
                 SUPPLY_VOLTAGE_RANGE=([0.93, 1.0], [0.90, 1.02])[st - 1], SOLREF_RANGE=([0.012, 0.03], [0.01, 0.04])[st - 1],
                 PAYLOAD_RANGE=([0.0, 4.0], [0.0, 8.0])[st - 1], COM_XY_RANGE=(0.03, 0.05)[st - 1],
                 PUSH_FORCE_Y=([50.0, 150.0], [80.0, 220.0])[st - 1], PUSH_FORCE_X=(60.0, 100.0)[st - 1],
                 LAG_PROBS=([0.7, 0.3, 0.0, 0.0], [0.6, 0.3, 0.1, 0.0])[st - 1],
                 NOISE_ANG_VEL=(0.08, 0.12)[st - 1], NOISE_GRAVITY=(0.03, 0.04)[st - 1],
                 NOISE_JOINT_POS=(0.008, 0.01)[st - 1], NOISE_JOINT_VEL=(0.2, 0.3)[st - 1])
        c['REWARD_WEIGHTS'].update(
            track_wz=4.0, track_vy=2.0, driver_track=8.0,     # turn, and turn rather than skid sideways
            yaw_rate_zero=-4.0, heading_drift=-6.0, lateral_drift=-2.5,   # heading is not observable: -16/-8 only taught it to refuse turns
            abad_mirror=-2.0,                                 # now applied only when going straight (env.py)
            transition_smooth=-0.02,                          # no jerks while blending between rolling and striding
            sat_run=-0.1,                                     # torque runs were 0.16 to 0.24 s against a 0.1 s rule
            cross_leg_clearance=-10.0)                        # no self-contact
        # ---------------- MK7: changes validated in xTerra_MK7/MK7_Track_B_Plan.pdf (Sec. 6 and 9) ----------------
        c.update(DISTILL_COEF=0.0,                            # M5: the gearbox owns low speed; a non-turning teacher suppressed turning (L4)
                 DISTILL2_COEF=(0.5, 0.2)[st - 1],            # M6/C3: stage 2 relaxes the self-anchor so the frontier lift is not cancelled
                 SAT_RUN_FREE=3.0, SAT_RUN_CAP=6.0,           # M4/C1: a run just past the 0.1 s rule costs ~0.36 m/s of speed, bounded (L6)
                 SPRINT_ABRUPT_PROB=0.2,                      # M3/C2: stops mostly ramped, like the 3.5 m/s^2 deploy ramp
                 SPRINT_COMMAND_ACCEL=[2.5, 4.0],
                 VX_MAX_END=(6.2, 6.8)[st - 1],               # M6: flat-dash frontier lift in stage 2 only
                 SPRINT_TERRAIN_CMD_MAX=6.2,                  # M6: non-flat dashes stay at the trained speed
                 SPRINT_STAIR_CMD_MAX=(5.0, 6.2)[st - 1],
                 PAYLOAD_RANGE=([0.0, 4.0], [0.0, 10.0])[st - 1],      # M7: problem statement in stage 2
                 PAYLOAD_INERTIA=(0.0, 0.01)[st - 1],
                 COM_XY_RANGE=(0.03, 0.07)[st - 1],
                 PUSH_FORCE_Y=([50.0, 150.0], [100.0, 250.0])[st - 1])
        c['REWARD_WEIGHTS'].update(brake_pitch=-10.0)         # M3/C2: pitch outweighs residual speed in abrupt stops
        c['_plan'] = 'mk7'

    c["_why"] = "single-network recipe: driver in sprint episodes, copy the low-speed network below 4.02 m/s, stops and turns, friction 0.45 to 1.0"
    return c
