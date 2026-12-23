"""Single source of truth for every number in the sprint pipeline.

Hardware numbers are copied from the robot constants and the starter deploy.yaml. Do not tune them.
Everything else can be overridden per experiment: set SPRINT_CFG to a JSON file (or inline JSON).
The overrides are applied at the bottom of this file and copied into each run folder.
"""

import os
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
THIS_DIR = Path(__file__).resolve().parent


def find_robot_xml() -> Path:
    """Locate the robot model file (it is third-party and not redistributed here).
    Order: $ROBOT_XML (path to the .xml), else the first non-scene xml under an `xmls` folder inside
    $ROBOT_ROOT, ./dark, ../dark or ../../dark relative to the repo."""
    if os.environ.get("ROBOT_XML"):
        return Path(os.environ["ROBOT_XML"]).expanduser().resolve()
    roots = [Path(os.environ["ROBOT_ROOT"]).expanduser()] if os.environ.get("ROBOT_ROOT") else []
    roots += [THIS_DIR.parents[0] / "dark", THIS_DIR.parents[1] / "dark", THIS_DIR.parents[2] / "dark"]
    for r in roots:
        if r.is_dir():
            for x in sorted(r.glob("**/xmls/*.xml")):
                if not x.name.startswith("scene"):
                    return x.resolve()
    raise FileNotFoundError("robot model not found: set ROBOT_XML=/path/to/robot.xml "
                            "(or ROBOT_ROOT=/path/to/the/official/repo)")


OFFICIAL_XML = find_robot_xml()
DEPLOY_TEMPLATE = THIS_DIR / "deploy_template.yaml"

# ----------------------------------------------------------------------------
# Timing (official deploy.yaml: policy_dt 0.02, decimation 4, sim_dt 0.005)
# ----------------------------------------------------------------------------
SIM_DT = 0.005
STOP_ALPHA = 0.0               # > 0: end training when the stride blend stays below this
STOP_ALPHA_AFTER = 30          # not before this many iterations
STOP_ALPHA_ITERS = 20          # consecutive iterations below it
MJX_ITERATIONS = 8             # solver iterations in the training model
MJX_ELLIPTIC = False           # elliptic friction cone and high impratio, like the evaluator
MJX_PLANE = False              # a plane just above the flat tiles, in place of heightfield contact there
DECIMATION = 4
POLICY_DT = SIM_DT * DECIMATION  # 0.02 s = 50 Hz

# ----------------------------------------------------------------------------
# Joint layout. Action order == qpos order == this list (verified by selftest).
# ----------------------------------------------------------------------------
JOINT_NAMES = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FL_wheel_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint", "FR_wheel_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint", "RL_wheel_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint", "RR_wheel_joint",
]
WHEEL_IDX = [3, 7, 11, 15]
LEG_IDX = [i for i in range(16) if i not in WHEEL_IDX]
WHEEL_MASK = np.array([0, 0, 0, 1] * 4, dtype=np.float32)
LEG_MASK = 1.0 - WHEEL_MASK

DEFAULT_JOINT_POS = np.array([
    0.0, 0.65, -1.44, 0.0,
    0.0, 0.65, -1.44, 0.0,
    0.0, 0.87, -1.37528, 0.0,
    0.0, 0.87, -1.37528, 0.0,
], dtype=np.float32)
SPAWN_HEIGHT = 0.45            # official INIT_STATE pos z (deploy.yaml init_pos_z)
NOMINAL_HEIGHT = 0.44049       # stance height with all wheels grounded

ACTION_SCALE = np.array([0.125, 0.25, 0.25, 5.0] * 4, dtype=np.float32)
RAW_ACTION_CLIP = 100.0        # official raw_action_clip
WHEEL_TARGET_CLIP = 45.0       # the starter contract: the action clip sits at the 45 rad/s no-load speed

# PD gains (official deploy.yaml stiffness / damping)
KP = np.array([40.0, 40.0, 40.0, 0.0] * 4, dtype=np.float32)
KD = np.array([1.0, 1.0, 1.0, 0.5] * 4, dtype=np.float32)

# DC motor law parameters (official deploy.yaml actuator block)
EFFORT_LIMIT = np.array([40.0, 40.0, 80.0, 14.0] * 4, dtype=np.float32)
SATURATION_EFFORT = np.array([40.0, 40.0, 80.0, 14.0] * 4, dtype=np.float32)
VELOCITY_LIMIT = np.array([19.0315, 19.0315, 9.51575, 45.0] * 4, dtype=np.float32)  # evaluator: 45

WHEEL_RADIUS = 0.086
WHEEL_MAX_SPEED = 40.0         # rad/s actually reachable -> 3.44 m/s

# Contact params copied from the official robot constants (full-collision setting)
WHEEL_FRICTION_NOMINAL = 0.6
WHEEL_SOLIMP = (0.9, 0.95, 0.023)

# ----------------------------------------------------------------------------
# Observation
# ----------------------------------------------------------------------------
HISTORY_LEN = 10
ONE_STEP_OBS = 60
OBS_DIM = HISTORY_LEN * ONE_STEP_OBS     # 600
ANG_VEL_SCALE = 0.25
JOINT_VEL_SCALE = 0.05
# Uniform noise half-widths, in RAW units (applied before scaling), from deploy.yaml
NOISE_ANG_VEL = 0.2
NOISE_GRAVITY = 0.05
NOISE_JOINT_POS = 0.01
NOISE_JOINT_VEL = 0.5
# Pose command is a DEVIATION from nominal: nominal stance == [0, 0, 0].
POSE_CMD = np.zeros(3, dtype=np.float32)

# Privileged critic info (order matters, see env._priv_aux):
#   lin_vel 3, contact 4, friction 1, patchiness 1, payload 1, com 3, push 2, lag 1,
#   rolling resistance 1, softness 1, motor strength 1, terrain under wheels 4, height scan 15
PRIV_DIM = 38
PARENT_CRITIC_OBS_DIM = ONE_STEP_OBS + PRIV_DIM  # 98
CRITIC_OBS_DIM = PARENT_CRITIC_OBS_DIM + 3       # + sin, cos, alpha

# ----------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------
LATENT_Z_DIM = 16
PHASE_DIM = 2                  # sin, cos of the stride phase
ACTOR_IN_DIM = ONE_STEP_OBS + 3 + LATENT_Z_DIM + PHASE_DIM   # 81
PARENT_ACTOR_IN_DIM = ONE_STEP_OBS + 3 + LATENT_Z_DIM        # 79
ACTOR_HIDDEN = (512, 256, 128)
CRITIC_HIDDEN = (512, 256, 128)
STRIDE_HIDDEN = (256, 128)      # the new high-speed network
INIT_NOISE_STD = 1.0
LOG_STD_MIN = -3.0
LOG_STD_MAX = 1.3862944        # log(4.0), the official std cap

# ----------------------------------------------------------------------------
# Episode / commands / curriculum
# ----------------------------------------------------------------------------
EPISODE_STEPS = 750            # 15 s
CMD_RESAMPLE_STEPS = 250       # 5 s
CMD_SETTLE_STEPS = 50          # 1 s; tracking error is measured only after this
ZERO_CMD_PROB = 0.08
SPRINT_CMD_PROB = 0.70         # episodes that are a straight dash: constant full-stick command
SPRINT_FLAT_PROB = 0.90        # of those, how many run on the flat tile
CURB_LEVEL_MAX = 9              # curb height = 2 + 10 * level / 9 cm
SPRINT_CURB_PROB = 0.0         # of those, how many run on the curb tile (height sampled across all levels)
SPRINT_AT_FRONTIER_PROB = 0.6  # of those, how many command exactly the frontier speed
SPRINT_YAW_PROB = 0.0          # of those, how many also command a small yaw rate
SPRINT_YAW = 0.5
# Opt-in recovery curriculum; defaults preserve previous experiment commands.
SPRINT_TRANSITION_PROB = 0.0
SPRINT_RUN_STEPS = (125, 225)       # 2.5 .. 4.5 s before stop/downshift/turn
SPRINT_RECOVERY_STEPS = (200, 300)  # 4 .. 6 s to brake and settle
SPRINT_ABRUPT_PROB = 0.5           # other half has an observed command ramp
SPRINT_COMMAND_ACCEL = (1.5, 3.0)  # m/s^2, command schedule only, NOT force
SPRINT_LOW_COMMAND = 2.0
SPRINT_TURN_RATE = 0.25
SPRINT_LANE_HALF_WIDTH = 0.0          # 0 disables a lane failure in training
# Opt-in lane-keeping driver in sprint episodes: the policy must follow turn commands at speed (the farm score's driver does the steering).
SPRINT_DRIVER_PROB = 0.0
DRIVER_KP_LAT, DRIVER_KP_HEAD, DRIVER_MAX_CORR, DRIVER_WZ_MAX = 0.3, 1.5, 0.35, 1.0
DRIVER_WANDER = 1.0                    # m, amplitude of the slow wander of the line the driver chases
DRIVER_WANDER_PERIOD = 10.0            # s
# Opt-in distillation: below DISTILL_V_MAX the policy copies a stateless teacher network (the low-speed gear), so one network does both bands.
DISTILL_V_MAX = 4.02
DISTILL_COEF = 0.0
DISTILL_ACTUAL_MAX = 100.0              # m/s, copy the teacher only while the robot is really this slow (a stop from 6 m/s is not the low gear's job)
DISTILL_ADV_THRESHOLD = 100.0          # release the copy on samples that are clearly better than average
DISTILL_MAX_SAMPLES = 32768            # teacher labels per rollout (computed once, on the CPU, only for samples that need them)
DISTILL2_COEF = 0.0                    # second teacher (the base network): holds the steady straight sprint while new skills are learned
DISTILL_ANNEAL_ITERS = 0               # >0: both weights fall linearly over this many iterations to DISTILL_FLOOR_FRAC of their value (kickstarting)
DISTILL_FLOOR_FRAC = 0.4
DISTILL2_SETTLE_TOL = 0.05
WHEEL_BRAKE_LIMIT = 1.0              # fraction of nominal directional braking torque
RSI_PROB = 0.6                 # dashes that start already rolling, wheels spun up (reference state init)
RSI_V_LO = 2.6
FLAT_ENV_PROB = 0.25           # non-sprint envs kept on easy terrain
TYPE_PROBS = (0.10, 0.30, 0.05, 0.20, 0.10, 0.10, 0.15)  # rough, steps, bumps, slopes, field, flat, curbs (non-sprint)
ACS_DV = 1.2                   # adaptive command scheduling: reference stays within this of the real speed
VX_GENERAL_MAX = 3.0           # non-sprint command ceiling
STAIR_COMMAND_MAX = 2.2        # training-only command distribution, not an actuator limit
SPRINT_TERRAIN_CMD_MAX = 100.0  # MK7 (M6): command cap for DASHES on any non-flat tile (100 = off)
SPRINT_STAIR_CMD_MAX = 2.2     # the same cap for DASH episodes on the stairs tile (raise it to train stairs at speed)
SPRINT_STEPS_PROB = 0.0        # of the dashes, how many run on the stairs tile at the dash command
SPRINT_STEPS_LEVEL_MAX = 9     # stair rise for those dashes: 3 + 9 * level / 9 cm, level drawn in 0..this
SPRINT_BUMPS_PROB = 0.0        # of the dashes, how many run on the speed-bump tile
SPRINT_BUMPS_LEVEL_MAX = 9
SPRINT_FIELD_PROB = 0.0        # of the dashes, how many cross the outdoor field (rocks, angled kerbs, slabs, debris)
SPRINT_FIELD_LEVEL_MAX = 9
TRACK_WZ_STD = 0.50            # rad/s, kernel width of track_wz when a turn is commanded
CRITIC_WARMUP_ITERS = 0        # first PPO updates of a run train only the critic and estimator (stale critic after a reward change)
VX_MIN = -0.5
VX_MAX_START = 3.20            # the frontier starts just above plain rolling
VX_MAX_END = 6.20              # beyond the 5.5 m/s target
YAW_ZERO_PROB = 0.5            # half of the command segments have no yaw / no lateral command,
LAT_ZERO_PROB = 0.5            # so the heading stays inside the 10 m wide terrain tile
VY_RANGE = 0.5
WZ_RANGE = 1.0
CURRICULUM_STEP = 0.0167       # 0.05 m/s of frontier per step
CURRICULUM_UP_GAP = 0.30       # frontier rises when frontier dashes reach (frontier - this)
CURRICULUM_UP_FALL = 0.12      # ... and fall less than this per finished dash episode
CURRICULUM_DOWN_FALL = 0.30    # frontier drops above this fall rate

# ----------------------------------------------------------------------------
# Domain randomization
# ----------------------------------------------------------------------------
FRICTION_RANGE = (0.5, 1.0)    # the evaluator wheel is 0.8; the hard stage widens this
PATCH_DEPTH_RANGE = (0.0, 0.5) # friction varies by up to this fraction across 2 m patches
PATCH_CELL = 2.0               # m
CRR_RANGE = (0.07, 0.14)       # evaluator: rolling friction 0.01 m / r 0.086 m = 0.116
CRR_ZERO_PROB = 0.0
SOLREF_RANGE = (0.01, 0.04)    # wheel contact time constant: higher = softer ground
MOTOR_STRENGTH_RANGE = (0.80, 1.05)   # scales saturation + effort limits
GAIN_SCALE_RANGE = (0.85, 1.15)        # scales Kp and Kd
NOMINAL_ENV_PROB = 0.2         # fraction of resets with no payload / no COM shift
PAYLOAD_RANGE = (0.0, 10.0)    # kg added to the base body
PAYLOAD_FULL_PROB = 0.0        # non-nominal resets that carry exactly the top of the range
PAYLOAD_INERTIA = 0.0          # m^2; base inertia grows by payload * this, 0 keeps the old behaviour
COM_XY_RANGE = 0.07            # +-m
COM_Z_RANGE = (0.0, 0.14)      # m
PUSH_INTERVAL_STEPS = (250, 500)
PUSH_DURATION_STEPS = 5        # 0.1 s
PUSH_FORCE_Y = (100.0, 250.0)  # N, random sign
PUSH_FORCE_X = 100.0           # +-N

# --- Electrical Bus & Voltage Sag Randomization (Section 4 Stress Axes) ---
V_NOMINAL = 48.0                        # Nominal 12S LiPo bus voltage [V]
SUPPLY_VOLTAGE_RANGE = (0.90, 1.02)     # Mild supply range so policy does not self-cap wheel speed
R_INT_RANGE = (0.02, 0.05)              # Low internal harness resistance [Ohm]
MOTOR_KT = np.array([1.2, 1.2, 1.8, 0.35] * 4, dtype=np.float32)  # Torque constant [N*m/A]
LAG_PROBS = (0.70, 0.30, 0.0, 0.0)      # 0, 1, 2, 3 steps of command delay; the hard stage widens this

# --- Stride reference (sprint/gait.py). Replaced by the gait search result via SPRINT_CFG. ---
GAIT = {"S": 0.26, "f": 3.6, "D": 0.62, "h": 0.035, "z0": -0.345, "dx_f": 0.03, "dx_r": -0.06, "delta": 0.0,
        "kap": 0.0, "arc": 0.0, "v_on": 2.7, "v_full": 3.6, "wheel_ff": 1.0, "dyn": 0.8, "lead": 0.0, "wheel_margin": 12.0,
        "k_yaw": 2.0,        # stride wheel law: wheel speed difference per rad/s of yaw-rate error (2.0 = the original law)
        "speed_cap": 0.0,    # 1: stride wheel target follows the speed command instead of always pushing past the current speed
        "kp_pitch": 0.15, "kd_pitch": 0.03, "kp_roll": 0.15, "kd_roll": 0.02}
PHASE_RESYNC = 0.0                      # 1/s; pull the env clock toward the phase measured from the legs
CLOSED_FRAC = 0.0                       # fraction of envs that run on the estimated phase instead of the clock
WHEEL_SAT_LIMIT = 0.78                  # wheel target limited so wheel torque stays under this share of available
LEG_SAT_LEVEL = 0.80                    # torque_sat penalty starts here
RELAX_DRIFT = 0.50                      # share of heading penalty dropped at full stride
RELAX_BODY = 0.65                       # same for vertical speed and orientation
RELAX_SMOOTH = 0.90                     # same for action smoothness
SAT_RUN_FREE = 4.0                      # policy steps above 80% torque that cost nothing (gate allows 5)
SAT_RUN_CAP = 5.0                       # the penalty stops growing past this many extra steps
INIT_STD_LEGS = 0.35                    # exploration reset on warm start; negative keeps the checkpoint value
INIT_STD_WHEELS = 0.20

# Terrain curriculum (per env, legged_gym style)
TERRAIN_MIN_LEVEL = 0          # 0..9; envs spawn across levels 0..9 (flat ground + obstacles)
TERRAIN_GOOD_ERR = 0.65        # mean |vx error| over the episode to count as "tracked well"
TERRAIN_PROMOTE_DIST = 15.0    # m travelled for an early end (out of tile) to still count
TERRAIN_SPEED_GATE_LEVEL = 5   # speed curriculum is judged on terrain level <= 5

# ----------------------------------------------------------------------------
# Rewards (sum is multiplied by POLICY_DT; termination penalty is not)
# ----------------------------------------------------------------------------
REWARD_WEIGHTS = {
    "track_vx": 2.5,           # velocity tracking toward the scheduled (ACS) reference
    "speed": 6.0,              # dash episodes: linear pay for real forward speed, up to the command
    "track_vy": 1.0,
    "track_wz": 1.0,
    "yaw_rate_zero": -10.0,
    "heading_drift": -16.0,
    "lateral_drift": -8.0,
    "wheel_target_diff": -2.0,
    "lin_vel_z": -2.0,
    "ang_vel_xy": -0.05,
    "orientation": -5.0,
    "base_height": 0.5,
    "stand_still": -1.0,
    "stop_motion": 0.0,       # true motion at a commanded stop, outside ACS clipping
    "brake_pitch": 0.0,       # body pitch and pitch rate while braking to a commanded stop (the nose-dive)
    "driver_track": 0.0,      # sharp reward for following the driver's turn command (sigma 0.25 rad/s)
    "joint_limits": -10.0,
    "action_rate": -0.01,
    "action_smooth": -0.005,
    "leg_torques": -2.0e-5,
    "energy": -1.0e-4,
    "stance_slip": -0.05,      # grounded wheel: rim speed against hub speed over the ground
    "touchdown": -0.5,         # ground speed matching: rim against hub at the moment of contact
    "stride_gear": 0.5,        # grounded hub sweeping back under the trunk (m/s, clipped)
    "contact_sched": 1.0,      # periodic reward: wheel contact follows the reference phase
    "abad_mirror": -2.0,        # hips mirrored left to right, against a yaw bias
    "sat_run": -0.05,            # squared samples beyond SAT_RUN_FREE in a row above 80% torque, per joint
    "torque_sat": -2.0,        # soft barrier above LEG_SAT_LEVEL of available torque
    "cross_leg_clearance": -5.0,  # same-side wheel distance barrier
    "transition_smooth": 0.0,  # action change while blending between rolling and striding (0 < alpha < 1)
}
TERMINATION_PENALTY = -4.0
CROSS_LEG_MIN = 0.205         # m, wheel centres on one side; wheels are r = 0.086
CROUCH_AT_TOP_SPEED = 0.05     # bounded crouch to protect knee-obstacle strikes
SOFT_LIMIT_FACTOR = 0.9

# --- Parent anchor: below this command the new policy is held to the parent, so the rolling band keeps working ---
ANCHOR_COEF = 2.0
ANCHOR_V_MAX = 2.6                      # m/s, command below which the anchor applies
ANCHOR_ADV_THRESHOLD = 0.25             # anchor off on samples that are clearly better than average
ANCHOR_MAX_ACTUAL_SPEED = 100.0        # opt-in: release parent anchor during fast braking
ANCHOR_COMMAND_TOL = 100.0             # opt-in: release anchor during command changes

# Terminations
MAX_TILT_COS = 0.342           # cos(70 deg)
MIN_BASE_Z = 0.18              # base height ABOVE the terrain under the wheels
MAX_BASE_Z = 0.80
MIN_KNEE_Z = 0.03              # knee height above the terrain under it            # calf collision cylinder touches ground below this

# ----------------------------------------------------------------------------
# PPO
# ----------------------------------------------------------------------------
NUM_STEPS = 24
NUM_EPOCHS = 5
NUM_MINIBATCHES = 4
GAMMA = 0.99
LAM = 0.95
CLIP_PARAM = 0.2
VALUE_COEF = 1.0
ENTROPY_COEF = 0.005
LR_INIT = 1.0e-4
LR_MIN = 3.0e-5
LR_MAX = 3.0e-4
DESIRED_KL = 0.015
MAX_GRAD_NORM = 1.0
EST_LR = 3.0e-4                # the parent estimator only needs to adapt, not relearn
PHASE_LR = 1.0e-3
EST_COEF = {"vel": 1.0, "slip": 0.5, "contact": 0.5, "env": 0.5, "terrain": 0.5, "phase": 2.0}

# ----------------------------------------------------------------------------
# Per-experiment overrides: SPRINT_CFG = path to a JSON file, or inline JSON.
# Dicts merge (REWARD_WEIGHTS, GAIT); everything else replaces. Unknown names fail loudly.
# ----------------------------------------------------------------------------
OVERRIDES = {}


def _apply_overrides() -> None:
    import json
    raw = os.environ.get("SPRINT_CFG", "").strip()
    if not raw:
        return
    cfg = json.loads(raw) if raw.startswith("{") else json.loads(Path(raw).read_text())
    g = globals()
    for k, v in cfg.items():
        if k.startswith("_"):      # comments
            continue
        if k not in g or not k.isupper():
            raise KeyError(f"SPRINT_CFG: unknown constant {k}")
        if isinstance(g[k], dict):
            unknown = set(v) - set(g[k])
            if unknown:
                raise KeyError(f"SPRINT_CFG: {k} has unknown keys {sorted(unknown)}")
            g[k] = {**g[k], **v}
        elif isinstance(g[k], tuple):
            g[k] = tuple(v)
        elif isinstance(g[k], np.ndarray):
            g[k] = np.array(v, dtype=g[k].dtype)
        else:
            g[k] = v
    OVERRIDES.update(cfg)


_apply_overrides()
