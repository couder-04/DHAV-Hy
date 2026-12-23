"""Recovery-first PPO continuation; unchanged network dimensions and hardware."""
import json
from pathlib import Path


def config(checkpoint, stage):
    import torch
    here = Path(__file__).resolve().parent
    c = json.loads((here.parent / 'h100' / 'cfg_h100.json').read_text())
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if 'gait' not in ck or 'actor_stride.0.weight' not in ck['model']:
        raise ValueError('Expected a trained sprint checkpoint with gait metadata')
    # Load EXACT reference geometry used by these weights, never a different fast script.
    c.update(GAIT=ck['gait'], CURRICULUM_STEP=0.0, RELAX_DRIFT=0.0,
             SPRINT_TRANSITION_PROB=0.20 if stage == 0 else 0.40,
             SPRINT_RUN_STEPS=[125,225], SPRINT_RECOVERY_STEPS=[200,300],
             SPRINT_ABRUPT_PROB=0.5, SPRINT_COMMAND_ACCEL=[1.5,3.0],
             SPRINT_LOW_COMMAND=2.0, SPRINT_TURN_RATE=0.20,
             SPRINT_LANE_HALF_WIDTH=2.5, ANCHOR_MAX_ACTUAL_SPEED=2.6, ANCHOR_COMMAND_TOL=0.03,
             PAYLOAD_RANGE=[0.0,0.0], NOMINAL_ENV_PROB=0.6,
             CRR_ZERO_PROB=0.5, FRICTION_RANGE=[0.8,1.0], SOLREF_RANGE=[0.015,0.025],
             MOTOR_STRENGTH_RANGE=[0.95,1.0], GAIN_SCALE_RANGE=[0.95,1.05], SUPPLY_VOLTAGE_RANGE=[0.97,1.0],
             NOISE_ANG_VEL=0.04, NOISE_GRAVITY=0.02, NOISE_JOINT_POS=0.006, NOISE_JOINT_VEL=0.1,
             WHEEL_SAT_LIMIT=0.85, WHEEL_BRAKE_LIMIT=0.75, LEG_SAT_LEVEL=0.8,
             MIN_KNEE_Z=-1.0, MIN_BASE_Z=0.12, MAX_TILT_COS=0.342,
             SPRINT_CMD_PROB=0.85, SPRINT_AT_FRONTIER_PROB=0.8, SPRINT_YAW_PROB=0.15,
             SPRINT_YAW=0.25, RSI_PROB=0.25, INIT_STD_LEGS=-1.0, INIT_STD_WHEELS=-1.0,
             LR_INIT=1e-5, LR_MIN=5e-6, LR_MAX=2e-5, EST_LR=3e-5,
             CLOSED_FRAC=(0.5,0.75,1.0)[stage], PHASE_LR=1e-4,
             STOP_ALPHA=0.0,  # alpha averages include commanded stops; monitoring it would stop healthy training
             SPRINT_FLAT_PROB=0.75 if stage == 0 else (0.60 if stage == 1 else 0.50),
             SPRINT_CURB_PROB=0.15 if stage == 0 else 0.20,
             CURB_LEVEL_MAX=4 if stage < 2 else 6, STAIR_COMMAND_MAX=2.0 if stage < 2 else 2.5)
    c['REWARD_WEIGHTS'].update(sat_run=-0.05, track_wz=2.0, abad_mirror=-2.0,
                               stop_motion=-0.5, heading_drift=-16.0, lateral_drift=-8.0, yaw_rate_zero=-10.0)
    c['_why'] = 'Recovery-first continuation; same trained gait, command transitions, braking limiter, fixed straight reference'
    return c
