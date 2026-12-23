"""Single source of truth for every number in the training pipeline.

Hardware numbers are COPIED from the official repo (its robot constants file and its
submission deploy.yaml). Do not tune them.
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
WHEEL_TARGET_CLIP = 38.0       # wheel velocity-target clip (gate-compliant at 38.0 rad/s)

# PD gains (official deploy.yaml stiffness / damping)
KP = np.array([40.0, 40.0, 40.0, 0.0] * 4, dtype=np.float32)
KD = np.array([1.0, 1.0, 1.0, 0.5] * 4, dtype=np.float32)

# DC motor law parameters (official deploy.yaml actuator block)
EFFORT_LIMIT = np.array([40.0, 40.0, 80.0, 14.0] * 4, dtype=np.float32)
SATURATION_EFFORT = np.array([40.0, 40.0, 80.0, 14.0] * 4, dtype=np.float32)
VELOCITY_LIMIT = np.array([19.0315, 19.0315, 9.51575, 40.0] * 4, dtype=np.float32)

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
CRITIC_OBS_DIM = ONE_STEP_OBS + PRIV_DIM  # 98

# ----------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------
LATENT_Z_DIM = 16
ACTOR_IN_DIM = ONE_STEP_OBS + 3 + LATENT_Z_DIM   # 79
ACTOR_HIDDEN = (512, 256, 128)
CRITIC_HIDDEN = (512, 256, 128)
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
SPRINT_CMD_PROB = 0.35         # 35% of envs sample straight high-speed sprint (RMA rel_atcap_envs)
FLAT_ENV_PROB = 0.25           # 25% of envs remain on flat/easy terrain (lvl <= 2) for top-speed sprint
VX_MIN = -0.5
VX_MAX_START = 2.80            # elevated starting command speed for v2 pipeline
VX_MAX_END = 4.80              # command ceiling expanded to 4.8 m/s
YAW_ZERO_PROB = 0.5            # half of the command segments have no yaw / no lateral command,
LAT_ZERO_PROB = 0.5            # so the heading stays inside the 10 m wide terrain tile
VY_RANGE = 0.5
WZ_RANGE = 1.0
CURRICULUM_STEP = 0.05         # fast level progression
CURRICULUM_UP_ERR = 0.95       # tracking error tolerance scaled for high speed
CURRICULUM_UP_FALL = 0.25      # fall rate threshold for hard terrain progression
CURRICULUM_DOWN_ERR = 1.40     # tracking error demote threshold
CURRICULUM_DOWN_FALL = 0.45    # fall rate demotion threshold

# ----------------------------------------------------------------------------
# Domain randomization
# ----------------------------------------------------------------------------
FRICTION_RANGE = (0.3, 1.0)    # wet grass .. dry turf
PATCH_DEPTH_RANGE = (0.0, 0.5) # friction varies by up to this fraction across 2 m patches
PATCH_CELL = 2.0               # m
CRR_RANGE = (0.0, 0.08)        # rolling resistance (grass drag); 30% of envs have none
CRR_ZERO_PROB = 0.3
SOLREF_RANGE = (0.01, 0.04)    # wheel contact time constant: higher = softer ground
MOTOR_STRENGTH_RANGE = (0.80, 1.05)   # scales saturation + effort limits
GAIN_SCALE_RANGE = (0.85, 1.15)        # scales Kp and Kd
NOMINAL_ENV_PROB = 0.2         # fraction of resets with no payload / no COM shift
PAYLOAD_RANGE = (0.0, 10.0)    # kg added to the base body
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
LAG_PROBS = (0.35, 0.35, 0.20, 0.10)    # 0, 1, 2, 3 steps (0, 20, 40, 60 ms command delay)

# --- Harmonic Overdrive Skating Constants ---
SKATE_FREQ_HZ = 2.6                     # 2.6 Hz diagonal stride clock
SKATE_CLEARANCE_TARGET = 0.030          # 3.0 cm wheel lift target during recovery swing
SKATE_VX_THRESHOLD = 2.60               # Speed [m/s] above which skating gate activates

# --- CaT (Constraints as Terminations) Soft Thresholds ---
CAT_CURRENT_SOFT = 85.0                 # [A] soft bus current threshold
CAT_CURRENT_HARD = 110.0                # [A] peak BMS current limit
CAT_TILT_COS_SOFT = 0.819               # cos(35 deg) soft pitch/roll threshold
CAT_P_MAX = 0.0                         # Disabled return discounting so policy pushes hard

# Terrain curriculum (per env, legged_gym style)
TERRAIN_MIN_LEVEL = 0          # 0..9; envs spawn across levels 0..9 (flat ground + obstacles)
TERRAIN_GOOD_ERR = 0.65        # mean |vx error| over the episode to count as "tracked well"
TERRAIN_PROMOTE_DIST = 15.0    # m travelled for an early end (out of tile) to still count
TERRAIN_SPEED_GATE_LEVEL = 5   # speed curriculum is judged on terrain level <= 5

# ----------------------------------------------------------------------------
# Rewards (sum is multiplied by POLICY_DT; termination penalty is not)
# ----------------------------------------------------------------------------
REWARD_WEIGHTS = {
    "track_vx": 2.5,           # linear velocity tracking
    "track_vy": 1.0,
    "track_wz": 1.0,
    "yaw_rate_zero": -5.0,     # aggressive quadratic penalty on wz when commanded wz == 0
    "heading_drift": -6.0,     # cumulative world heading lock sin(yaw - ref_yaw)^2 for 100m dash
    "lateral_drift": -2.5,     # lateral velocity & centerline lock when going straight
    "wheel_target_diff": -2.0, # penalty on left-right wheel target disparity when wz == 0
    "lin_vel_z": -2.0,
    "ang_vel_xy": -0.05,
    "orientation": -5.0,
    "base_height": 0.5,
    "stand_still": -1.0,
    "joint_limits": -10.0,
    "action_rate": -0.01,
    "action_smooth": -0.005,
    "leg_torques": -2.0e-5,
    "energy": -1.0e-4,
    "wheel_slip": -0.2,
    "torque_sat": -2.5,        # soft barrier above 72% available torque (prevents sat80 gate failures)
    "skate_sweep": 1.2,        # overdrive backward leg sweep under contact
    "skate_thrust": 0.8,       # overdrive gravity-compensated forward acceleration
    "skate_clearance": 0.4,    # diagonal recovery wheel clearance
    "cross_leg_clearance": -5.0,  # front-rear wheel collision barrier (< 0.22 m)
}
TERMINATION_PENALTY = -2.0
CROUCH_AT_TOP_SPEED = 0.05     # bounded crouch to protect knee-obstacle strikes
SOFT_LIMIT_FACTOR = 0.9

# --- Self-Anchor Distillation ---
ANCHOR_COEF_INIT = 0.50                 # Initial weight on stageA/model_3000.pt anchor
ANCHOR_COEF_FINAL = 0.05                # Final weight after curriculum warmup
ANCHOR_ADV_THRESHOLD = 0.25             # Disable anchor on samples where new action has A_hat >= 0.25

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
LR_INIT = 5.0e-4
LR_MIN = 1.0e-4
LR_MAX = 5.0e-3
DESIRED_KL = 0.015
MAX_GRAD_NORM = 1.0
EST_LR = 1.0e-3
EST_COEF = {"vel": 1.0, "slip": 0.5, "contact": 0.5, "env": 0.5, "terrain": 0.5}
