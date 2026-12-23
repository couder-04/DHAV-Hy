"""MK9: every number of the adaptive MK8-derived base policy (MK8_Stable + hardware adaptation), in one place.

Hardware numbers are copied from the official deploy.yaml / robot constants and are not tuned.
Everything else can be overridden per stage: MK9_CFG = path to a JSON file (or inline JSON); dicts merge, unknown names fail.

Design source: the organisers' review meeting (Nov 2026) and our measurements (validation/compliance.py, pushtest.py).
Each block says which organiser criterion it serves.
"""

import os
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent


def find_robot_xml(required: bool = False) -> Path | None:
    """$ROBOT_XML, else the first non-scene xml under an `xmls` folder in $ROBOT_ROOT or parent dirs."""
    if os.environ.get("ROBOT_XML"):
        return Path(os.environ["ROBOT_XML"]).expanduser().resolve()
    candidates = [Path(os.environ["ROBOT_ROOT"]).expanduser()] if os.environ.get("ROBOT_ROOT") else []
    candidates += [ROOT, ROOT.parent, ROOT.parents[1]]
    for root in candidates:
        for x in sorted(root.glob("**/xmls/*.xml")):
            if not x.name.startswith("scene"):
                return x.resolve()
    if required:
        raise FileNotFoundError("robot model not found: set ROBOT_ROOT or ROBOT_XML")
    return None


OFFICIAL_XML = find_robot_xml(required=False)
DEPLOY_TEMPLATE = THIS_DIR / "deploy_template.yaml"

# ---------------------------------------------------------------- timing (official: 50 Hz policy, 200 Hz physics)
SIM_DT = 0.005
DECIMATION = 4
POLICY_DT = SIM_DT * DECIMATION
MJX_ITERATIONS = 8
MJX_ELLIPTIC = False              # pyramidal cone in training (as MK7); the CPU evaluator checks the policy with its own contact model
MJX_PLANE = False
WHEEL_CONDIM = 3                  # 6 = sliding + torsional + rolling friction, as the evaluator's robot file (condim 6, friction 0.8 0.02 0.01)
WHEEL_TORSION = 0.005             # torsional friction coefficient (evaluator 0.02); used with condim >= 4
WHEEL_ROLLING = 0.0001            # rolling friction coefficient (evaluator 0.01); used with condim 6

# ---------------------------------------------------------------- joints (action order == qpos order)
JOINT_NAMES = [f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
WHEEL_IDX = [3, 7, 11, 15]
LEG_IDX = [i for i in range(16) if i not in WHEEL_IDX]
HIP_IDX = [0, 4, 8, 12]
WHEEL_MASK = np.array([0, 0, 0, 1] * 4, dtype=np.float32)
LEG_MASK = 1.0 - WHEEL_MASK
DEFAULT_JOINT_POS = np.array([0.0, 0.65, -1.44, 0.0, 0.0, 0.65, -1.44, 0.0,
                              0.0, 0.87, -1.37528, 0.0, 0.0, 0.87, -1.37528, 0.0], dtype=np.float32)
SPAWN_HEIGHT = 0.45
NOMINAL_HEIGHT = 0.44049          # base height with all wheels grounded at the default pose (measured)
NOMINAL_TRACK = 0.396             # left-right wheel-centre distance at the default pose (measured)
ROBOT_MASS = 22.914

ACTION_SCALE = np.array([0.125, 0.25, 0.25, 5.0] * 4, dtype=np.float32)
RAW_ACTION_CLIP = 100.0
WHEEL_TARGET_CLIP = 45.0
KP = np.array([40.0, 40.0, 40.0, 0.0] * 4, dtype=np.float32)
KD = np.array([1.0, 1.0, 1.0, 0.5] * 4, dtype=np.float32)
EFFORT_LIMIT = np.array([40.0, 40.0, 80.0, 14.0] * 4, dtype=np.float32)
SATURATION_EFFORT = np.array([40.0, 40.0, 80.0, 14.0] * 4, dtype=np.float32)
VELOCITY_LIMIT = np.array([19.0315, 19.0315, 9.51575, 45.0] * 4, dtype=np.float32)
WHEEL_RADIUS = 0.086
WHEEL_FRICTION_NOMINAL = 0.6
WHEEL_SOLIMP = (0.9, 0.95, 0.023)

# wheel drive / brake limiter, applied identically in training and in the export (validated in MK7: no loaded-stop falls)
WHEEL_SAT_LIMIT = 0.85            # drive target keeps wheel torque under this share of what is available
WHEEL_BRAKE_LIMIT = 0.2           # braking: target >= dq - 0.2*14/0.5 = dq - 5.6 rad/s -> 2.8 Nm/wheel -> 130 N -> 5.7 m/s^2 at 22.9 kg,
                                  # below the 7.2 m/s^2 pitch-over limit of the empty robot (physics_limits.py)

# ---------------------------------------------------------------- observation (official layout, 10 frames x 60, term-major at deploy)
HISTORY_LEN = 10
ONE_STEP_OBS = 60
OBS_DIM = HISTORY_LEN * ONE_STEP_OBS
ANG_VEL_SCALE = 0.25
JOINT_VEL_SCALE = 0.05
NOISE_ANG_VEL = 0.2               # official deploy.yaml noise (MK7 had reduced these; MK8 trains with the official values)
NOISE_GRAVITY = 0.05
NOISE_JOINT_POS = 0.01
NOISE_JOINT_VEL = 0.5
GYRO_BIAS = 0.03                  # rad/s per-episode constant IMU bias (sim2real: the real gyro is biased)
POSE_CMD = np.zeros(3, dtype=np.float32)

# privileged critic inputs (env._priv_aux):
#  lin_vel 3, contact 4, friction 1, patch 1, payload 1, com 3, push force 3, push offset 3, lag 1, crr 1, softness 1,
#  leg strength 1, wheel strength 1, gyro bias 3, terrain under wheels 4, height scan 15, command target 3, recover 1,
#  stepping phase sin/cos 2, stepping gate 1
PRIV_DIM = 53 + 6                 # MK9: + leg speed scale, wheel no-load, leg / wheel curve shape, sub-step lag, descriptor known
CRITIC_OBS_DIM = ONE_STEP_OBS + PRIV_DIM

# ---------------------------------------------------------------- network (actor input == safe_ffb_r0's, so it warm-starts unchanged)
LATENT_Z_DIM = 16
MIRROR_AVG = True                 # mirror-averaged policy (MK8: no left/right bias). The SPRINT network sets False: an equivariant policy
                                  # cannot start an asymmetric (rotary) gallop from a symmetric rolling state (distillation v2: alone it
                                  # fell back to rolling; with 2 % teacher steps breaking the symmetry it held the gait at 3.64 m/s)
RECOVERY_STEP = False             # MK9 base: a standing robot with splayed / crossed legs steps in place to recover its stance (stepgait
                                  # REC_*). MK8 Kaggle gate: "stance recovered" / "stance width recovered" failed after every push test
HW_DESC_DIM = 6                   # MK9 hardware descriptor (see HW_* below), an actor input carried in step_state[2:8]
ACTOR_IN_DIM = ONE_STEP_OBS + 3 + LATENT_Z_DIM + HW_DESC_DIM    # 85 (MK8: 79; warm start pads the new columns with zeros)
STEP_STATE_DIM = 2 + HW_DESC_DIM  # (phase, gate) of the stepping reference + the descriptor
ENV_AUX_DIM = 10                  # estimator env head: MK8's 5 + leg strength, leg speed, wheel strength, wheel no-load, latency
ACTOR_HIDDEN = (512, 256, 128)
CRITIC_HIDDEN = (512, 256, 128)
INIT_NOISE_STD = 1.0
LOG_STD_MIN = -3.0
LOG_STD_MAX = 1.3862944
LOG_STD_MAX_WHEELS = -0.6931472  # MK9: wheel exploration std <= 0.5 action units. MK8 (Kaggle): the wheel limiter clips targets, so wheel
                                  # noise cost almost nothing while the entropy bonus paid for it: std grew 0.2 -> 4.0 (the cap) by it
                                  # ~1300 of stage 2 in both seeds, and training cruise error rose 0.05 -> 0.5-0.8
# fixed skid-steer wheel law (action units; left wheels -d, right +d), the structure of MK7's yaw wheel law:
#   d = YAW_FF_KIN * wz_cmd + YAW_FF_FB * clip(wz_cmd - wz_meas, +-1),   wz_meas = gyro z averaged over the last 3 frames
# Why: turning in place needs 1.3-3.8 action units of opposite wheel command before the tyre scrub (29-88 N m at mu 0.4-1.2)
# breaks loose, so exploration never found it (300-iteration test: turn error flat at 0.57). A fixed offset either cannot break
# loose or overshoots once loose (K = 4 alone: 1.28 rad/s for 0.5 at mu 0.6, falls at mu >= 1.0). The feedback gives torque while
# stuck and fades as the rate is reached. KIN = half track / wheel radius / 5 = 0.46 (pure kinematics); FB chosen by the sweep in
# validation (README).
# Gain sweep on the warm start (evaluator physics, 0.5 rad/s): while moving at 2 m/s, mu 1.0, FB 0 / 1.5 / 3 / 5 gave 0.10 / 0.24 /
# 0.33 / 0.38 rad/s with roll <= 3.6 deg. In place it made the body roll 11-49 deg at mu 0.6-1.2, and FB 5 fell: skid-steering
# in place at high friction is unsafe (organisers: "yaw that only works because friction is low"). So the law fades in with the
# forward command: x clip(|vx_cmd| / YAW_FF_V, 0, 1); turning in place is left to the policy.
YAW_FF_KIN = 0.46
YAW_FF_FB = 3.0
YAW_FF_V = 0.5
YAW_FF_ERR_CLIP = 0.3             # rad/s, feedback error clip, and
YAW_FF_MAX = 0.5                  # action units, cap on the wheel difference: uncapped (error clip 1.0), sharp turns (1 rad/s at 1-2 m/s)
                                  # demanded ~2 units (~5 N m per wheel) while the robot had not reached the rate, and the legs collapsed
                                  # under the reaction torques (evaluator: roll 28-70 deg, falls; training: 14 % falls, all while turning)
YAW_FF_WZ_ON = 0.1                # feedback acts only with a turn command (fades in over |wz_cmd| 0..0.1): on straight commands the
                                  # gyro noise (+-0.2 rad/s, official) made it jitter the wheels (reward_check: wheel_target_diff
                                  # -10/s while cruising)
INIT_STD_LEGS = 0.30              # exploration on warm start (new skills: stepping, stance recovery)
INIT_STD_WHEELS = 0.20

# ---------------------------------------------------------------- commands  (organisers: track vx, vy, yaw; only in-scope commands count)
EPISODE_STEPS = 750               # 15 s
CMD_RESAMPLE_STEPS = (200, 300)   # 4-6 s per command segment
CMD_SETTLE_STEPS = 50
VX_MIN, VX_MAX = -0.5, 3.0        # rolling only: measured top speed of rolling is ~2.8-2.9 m/s (wheel no-load 3.44)
VY_MAX = 0.5                      # official twist range
WZ_MAX = 1.0                      # official range is +-0.5; trained to 1.0 for margin
A_LAT_MAX = 2.0                   # m/s^2: turn while moving limited to wz <= A_LAT_MAX / v (rollover worst case 2.54 with 10 kg + CoM)
#            stand  cruise cruise_turn turn_in_place sidewalk omni  reverse sprint
MODE_PROBS = (0.20, 0.24, 0.16, 0.12, 0.12, 0.10, 0.06, 0.00)
MODES = ("stand", "cruise", "cruise_turn", "turn", "sidewalk", "omni", "reverse", "sprint")
# MK9 sprint mode (weight 0 in the base; cfg/sprint_*.json switch it on): straight high-speed commands
SPRINT_VX = (3.0, 6.0)            # m/s commanded
SPRINT_VY = 0.1
SPRINT_WZ = 0.2
SPRINT_GATE_V = (2.0, 3.0)        # sprint reward terms fade in with the forward command between these (probe 2: 3-4 was too late)
CRUISE_HI_PROB = 0.0              # MK9: share of cruise commands drawn from [CRUISE_HI_VX, VX_MAX] (speed stages)
CRUISE_HI_VX = 2.2
CMD_STEP_PROB = 0.5               # half of the command changes are steps (the robot must not jerk), half are ramps
CMD_ACCEL = (1.0, 3.0)            # m/s^2 ramp rate for vx / vy
CMD_YAW_ACCEL = (1.5, 4.0)        # rad/s^2 ramp rate for wz
ACS_DV = 1.0                      # tracking reference never more than this away from the real speed

# ---------------------------------------------------------------- terrain (no stairs: organisers)
TERRAIN_TYPES = ("rough", "field", "bumps", "slopes", "flat", "curbs")
TYPE_PROBS = (0.25, 0.22, 0.10, 0.10, 0.23, 0.10)
FLAT_ENV_PROB = 0.20              # envs placed on levels 0-2 regardless of curriculum
TERRAIN_MIN_LEVEL = 0
TERRAIN_GOOD_ERR = 0.35           # mean |v error| (m/s) over the episode to be promoted
TERRAIN_PROMOTE_DIST = 0.0        # promotion on timeout only (the robot is not a sprinter)

# ---------------------------------------------------------------- domain randomisation (stage 2 values; stage 1 overrides)
FRICTION_RANGE = (0.4, 1.2)       # wet grass .. high friction (organisers test yaw at higher friction)
PATCH_DEPTH_RANGE = (0.0, 0.4)
PATCH_CELL = 2.0
CRR_RANGE = (0.07, 0.14)          # rolling resistance (grass); evaluator 0.116
CRR_ZERO_PROB = 0.3
SOLREF_RANGE = (0.01, 0.04)       # soft ground
LEG_STRENGTH_RANGE = (0.60, 1.00) # hardware legs are derated: do not rely on peak torque (organisers)
WHEEL_STRENGTH_RANGE = (0.80, 1.05)
GAIN_SCALE_RANGE = (0.85, 1.15)
SUPPLY_VOLTAGE_RANGE = (0.88, 1.02)
NOMINAL_ENV_PROB = 0.20
PAYLOAD_RANGE = (0.0, 10.0)
PAYLOAD_INERTIA = 0.01
COM_XY_RANGE = 0.07
COM_Z_RANGE = (0.0, 0.14)
LAG_PROBS = (0.40, 0.35, 0.20, 0.05)   # 0..3 policy steps of actuation delay (0-60 ms)

# ---------------------------------------------------------------- MK9: hardware adaptation (the dyno curve is not known yet)
# The motor law stays the organisers' DC law, generalised:  drive capacity = stall * (1 - r^gamma) for 0 <= r = v / no_load <= 1
# (linear past no-load and on the braking side, so braking stays the flipped curve); no-load speed scales with the leg speed
# factor AND the supply voltage (back-EMF), torque with strength and voltage. gamma 1 = the official linear law.
LEG_SPEED_RANGE = (0.80, 1.05)    # leg no-load speed factor (organisers: the linear droop is approximate; thermal / voltage sag)
LEG_GAMMA_RANGE = (0.80, 1.25)    # leg curve shape: < 1 droops early (weaker mid-speed), > 1 holds torque longer
WHEEL_GAMMA_RANGE = (0.85, 1.15)
WHEEL_NOLOAD_RANGE = (42.0, 60.0) # rad/s: the organisers' 45 is a placeholder; a faster real wheel must be usable, not just survived
SUBLAG_PROBS = (0.40, 0.30, 0.20, 0.10)  # extra 0..3 physics sub-steps (0-15 ms) of actuation delay on top of LAG_PROBS
# Hardware descriptor (actor input, baked into the exported TorchScript once the dyno is known, zeros = unknown):
#   [known, (leg_k - 0.8)/0.2, (leg_speed - 0.925)/0.125, (wheel_k - 0.925)/0.125, (wheel_noload - 50)/10, (latency_ms - 30)/30]
# Half the episodes see it (with dyno-measurement noise), half see zeros: the policy must work in both cases and the
# estimator (env head) learns to infer the same quantities from the history.
HW_KNOWN_PROB = 0.5
HW_DESC_NOISE = 0.05

# ---------------------------------------------------------------- MK9: organisers' measured leg curve (2026-11-21)
# tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2), 0 <= w <= 24.3 rad/s (hip / thigh; knee 2x torque at half speed).
# MEAS_CURVE on: per (non-nominal) episode the leg drive capacity is a blend (1 - a) * official linear law + a * measured
# curve, a ~ MEAS_ALPHA_RANGE, both scaled by the leg strength / supply sampling (margin below the p50 line), and the
# braking side (never measured) by BRAKE_K_RANGE. Nominal episodes stay the official law (the organisers' simulator).
# The old-law shape exponent is fixed at 1 while this is on; its privileged slot carries a instead.
MEAS_CURVE = False
MEAS_ALPHA_RANGE = (0.0, 1.0)
BRAKE_K_RANGE = (1.0, 1.0)
MEAS_PLATEAU = 38.71
MEAS_POLY = (53.34, 0.9759, 0.04997)

# pushes (organisers: 250 N, any time, also while moving; must survive repeated pushes; realistic hits at the hip)
PUSH_MODE_PROBS = (0.15, 0.50, 0.35)    # none, single pushes, bursts
PUSH_IMPULSE = (8.0, 32.0)              # N s (250 N x 0.1 s = 25 N s), 1.3x margin
PUSH_FORCE = (150.0, 320.0)             # N
PUSH_STEPS = (2, 8)                     # duration bounds, policy steps
PUSH_DOWN_PROB = 0.25                   # some pushes have a downward component ("a push from above")
PUSH_DOWN_FRAC = 0.5
PUSH_SITE_PROBS = (0.30, 0.50, 0.20)    # body CoM, one of the 4 hips (side of the body), random point on the trunk
PUSH_FIRST = (50, 200)                  # steps before the first push
PUSH_GAP_SINGLE = (150, 300)            # 3-6 s
PUSH_GAP_BURST = (50, 150)              # 1-3 s
HIP_SITES = np.array([[0.224, 0.10, 0.012], [0.224, -0.10, 0.012], [-0.224, 0.10, 0.012], [-0.224, -0.10, 0.012]], dtype=np.float32)
TRUNK_BOX = np.array([0.30, 0.12, 0.08], dtype=np.float32)   # half extents for random hit points (base frame)
RECOVER_DELAY = 15                      # steps after a push before posture terms return (reactive steps are free)
RECOVER_RAMP = 25                       # then ramp to full over this many steps

# ---------------------------------------------------------------- rewards (sum x POLICY_DT; termination penalty separate)
HEIGHT_DROP = 0.06                # target height = nominal - HEIGHT_DROP * min(1, |vx|/3)  (organisers: stay near stance)
HEIGHT_DEADBAND = 0.03
# (300-iteration confirmation, evaluator: with HEIGHT_DROP 0.02 and track_vx 2.0 the policy traded speed for height:
#  1 / 2 / 3 m/s -> 0.84 / 1.43 / 1.94; while cruising it gave up 0.99/s of track_vx for 2.42/s of base_height + pose)
POSE_SPEED_RELAX = 0.5            # thigh/calf pose weight x (1 - 0.5 min(1, |vx_cmd| / 3)); the hip side joint keeps full weight
POSE_W = np.array([6.0, 1.0, 0.5, 0.0] * 4, dtype=np.float32)   # hip side joint weighted most (organisers: keep it at 0); 3 -> 6 after the
                                                                   # 300-it run drifted to front-tuck / rear-splay of 0.09-0.12 rad
POSE_STAND_MULT = 4.0             # stance must be the easiest, firmest behaviour (organisers: no drift at zero command)
POSE_STEP_HIP_MULT = 0.3          # sidewalk / turn in place / omni: hips may swing to step
LEG_SAT_LEVEL = 0.60              # torque barrier starts at 60 % of AVAILABLE (derated) torque
SAT_RUN_FREE = 3.0
SAT_RUN_CAP = 6.0
KNEE_MARGIN = 0.08                # m: knee (calf link) above ground. Termination stays at 0.03 (contact)
SAME_SIDE_MARGIN = 0.26           # m: wheel centres FL-RL / FR-RR (wheels r 0.086 -> 9 cm gap)
LEFT_RIGHT_MARGIN = 0.24          # m: wheel centres FL-FR / RL-RR (nominal 0.396)
CLEARANCE_TARGET = 0.06           # m: swing wheel clearance rewarded in stepping modes
REWARD_WEIGHTS = {
    # tracking (positive)
    "track_vx": 3.0,                  # speed tracking must outweigh posture while moving (was 2.0: see HEIGHT_DROP note)
    "track_vy": 1.5,
    "track_wz": 2.0,
    # heading / path (pure vx command must not yaw)
    "heading_drift": -3.0,
    "lateral_drift": -1.0,
    # posture and stability
    "orientation": -10.0,
    "base_height": -1.0,
    "lin_vel_z": -2.0,
    "ang_vel_xy": -0.1,
    "pose": -1.5,
    "stand_motion": -1.0,             # standing x (vx^2 + vy^2 + 0.1 wz^2) / 0.01: 0.09 m/s of creep costs 0.8/s (organisers: no drift at zero command)
    # smoothness (organisers: no sudden or violent motion)
    "action_rate_legs": -0.02,
    "action_rate_wheels": -0.002,
    "action_smooth": -0.01,
    "joint_acc": -1.0e-5,
    # effort (COT is scored from battery power; legs are derated)
    "energy": -1.0e-3,                # 150-250 W rolling -> 0.15-0.25 /s (reward_check: -5e-4 was 0.3 % of the reward)
    "leg_torques": -5.0e-5,
    "torque_sat": -5.0,
    "sat_run": -0.1,
    # safety margins (MJX does not simulate self-contact: these distances are the only protection)
    "knee_clearance": -10.0,
    "same_side_clearance": -10.0,
    "left_right_clearance": -10.0,
    "joint_limits": -10.0,
    "rear_behind": 0.0,               # MK9: rear wheel more than REAR_BEHIND_FREE behind its hip (gate: rear wheels not behind hips, >= -0.12 m)
    # ground interaction (organisers: sliding instead of walking is a fail)
    "stance_slip": -0.05,
    "lateral_slide": -4.0,            # sliding sideways at 0.3 m/s on 4 wheels costs 1.4/s: more than it earns in vy tracking net of standing
    "wheel_target_diff": 0.0,         # REMOVED: it penalised the exploration noise on the wheels (-6/s with the actor frozen vs -0.35
                                      # deterministic) and the policy escaped it by saturating the brake limiter (all targets clipped equal):
                                      # robots crept backwards at 0.24-0.39 m/s at zero command (300-iteration confirmation run).
                                      # Straight driving is covered by heading_drift / track_wz.
    "swing_clearance": 0.5,           # only legs the stepping reference has in swing
    "contact_sched": 1.0,             # sg * mean(off the ground in reference swing, on it in stance)
    # ---- MK9 sprint terms (0 in the base; sprint stages set them). All gated by the forward command (SPRINT_GATE_V).
    "progress": 0.0,                  # clip(vx, -1, vx_cmd) / vx_cmd for forward commands >= 1 m/s: a gradient to go faster at ANY speed
                                      # (track_vx is flat far below the command because of ACS_DV: sprint probe 2 slowed down)
    "sprint_speed": 0.0,              # clip(min(vx, vx_cmd) - gate_lo, 0, 4)^2: super-linear speed incentive (superspeed com_vx_convex_bonus)
    "ref_prior": 0.0,                 # imitation of the recorded superspeed gait nearest the command (phase-free, mirror-symmetric)
    "wheel_prespin": 0.0,             # airborne wheels spun to ~0.85 of their no-load speed before touchdown (superspeed)
    "td_skid": 0.0,                   # touchdown braking skid (wheel ground speed above rim speed at first contact) (superspeed)
    "stance_retract": 0.0,            # thigh sweeping back while the wheel is on the ground (superspeed, contact-gated)
    "short_stance": 0.0,              # MK9 hardware: steps short of SPRINT_STANCE_MIN at each lift-off (latency tolerance)
    "landing": 0.0,                   # MK9 hardware: downward wheel speed^2 at touchdown (impact proxy; MJX has no contact forces here)
    "vert_accel": 0.0,                # MK9 hardware: body vertical acceleration beyond SPRINT_AZ_FREE (impact / bounce proxy)
    "sprint_head": 0.0,               # smooth_gallop: sin^2(heading - latched line heading), sprint-gated, straight commands
    "sprint_xtrack": 0.0,             # smooth_gallop: cross-track error^2 (clipped 3 m), sprint-gated, straight commands
    "sprint_jerk": 0.0,               # smooth_gallop: 1e-4 * sum leg joint acceleration^2, sprint-gated
    "sprint_lat": 0.0,                # MK9 sprint straightness: (vy - cmd_vy)^2 + 0.5 (wz - cmd_wz)^2, gated by the sprint command
    "sprint_over": 0.0,               # MK9 sprint tracking: relu(vx - cmd - SPRINT_OVER_FREE)^2 (gallop overshooting the command)
    "settle": 0.0,                    # MK9 base: standing 1-2 s after a push, sum relu(|q - q_def| - SETTLE_FREE)^2 (stance reset)
    "hip_abd": 0.0,                   # MK9 base: sum relu(|hip| - HIP_ABD_FREE)^2 outside stepping (payload splay)
    "hip_excess": 0.0,                # MK9 hardware: sum relu(|hip| - SPRINT_HIP_FREE)^2 (organisers: hip near 0)
}
HIP_X_REAR = 0.2235               # m: rear hip axis x in the base frame (MJCF), added back to get wheel-minus-hip
REAR_BEHIND_FREE = 0.10           # m: free zone (stance pose is 0.084 behind)
SPRINT_REFS = "refs/sprint_refs.npz"     # (R, K, 12) leg q / dq, (R, K, 4) contact, (R,) speed: analysis/reference_gaits.py
SPRINT_STANCE_MIN = 3             # policy steps (60 ms): a wheel lifting off earlier is penalised per missing step
SPRINT_STANCE_MIN_SUB = 12        # physics sub-steps (60 ms): short_stance is counted at this resolution (5 ms)
SPRINT_AZ_FREE = 15.0             # m/s^2 of body vertical acceleration allowed (about 1.5 g)
SPRINT_HIP_FREE = 0.15            # rad
SPRINT_PRESPIN = 0.85             # fraction of the wheel no-load speed targeted for airborne wheels
SAME_SIDE_TERM = 0.0              # m: terminate when same-side wheel centres come closer (0 = off; sprint 0.20 = 2.8 cm rim gap)
PRIOR_Q_STD = 0.45                # rad, imitation kernel width on joint angles (superspeed 0.45; sprint probe 3: rolling still scored 0.5)
PRIOR_DQ_STD = 4.5                # rad/s
RSI_PROB = 0.0                    # reference-state initialisation: share of SPRINT episodes that start already in the recorded gait
                                  # (random phase, its joint angles / velocities, wheel spin and body speed): learn to keep the gait
TERMINATION_PENALTY = -10.0
ROLL_START_PROB = 0.0             # sprint hardening: share of SPRINT episodes that start ROLLING in the normal stance (the router
ROLL_START_V = (2.5, 3.5)         # hand-over state: base policy at 2.5-3.5 m/s, wheels spinning, legs at the default pose)
STALL_TERM_V = 0.0                # sprint hardening: terminate when vx < this with a sprint command (>= STALL_CMD_MIN) held for
STALL_CMD_MIN = 3.5               # STALL_GRACE steps ("freeze" attractor of the sprint networks; 0 = off)
STALL_GRACE = 100                 # policy steps (2 s)
ANCHOR_CKPT = ""                  # sprint hardening: frozen policy (model_*.pt) the actor mean is pulled towards, sigma-normalised
ANCHOR_COEF = (0.0, 0.0)          # anchor weight, linear from [0] to [1] over ANCHOR_DECAY_ITERS (keeps the gallop while hardening)
ANCHOR_DECAY_ITERS = 300
SPRINT_OVER_FREE = 0.25          # m/s of overspeed allowed before sprint_over
HIP_ABD_FREE = 0.08               # rad: hip side joint allowed before hip_abd (gate: <= 0.15)
REWARD_RAMP = {}                  # smooth_gallop curriculum: {term: [weight_start, weight_end]}; progress advances 1/RAMP_ITERS per
RAMP_ITERS = 1000                 # iteration while the sprint speed holds (>= SPEED_GUARD x the first 20 iterations' mean), backs off
SPEED_GUARD = 0.97                # by half that otherwise: smoothness is bought only while speed is kept
SG_TURN_GAIN = 2.8               # stepgait overrides (stepgait.py reads them): yaw placement gain
SG_VY_GAIN = 1.4                 # lateral placement gain
SG_REC_HIP = (0.10, 0.15)        # recovery stepping fades in with standing hip error over this range (rad)
SG_REC_THIGH = (0.25, 0.35)      # ... or thigh error over this range
SETTLE_WINDOW = (50, 100)        # steps after a push in which a standing robot must have fully reset its stance (r["settle"])
SETTLE_FREE = 0.05               # rad of joint error allowed in that window
ACT_FILTER = 1.0                  # leg action filter a = F a_pi + (1 - F) a_prev (1 = off); the previous action is in the obs
SHIM_CORR = ()                    # damping shim (merged/kd_shim.py): action += SHIM_CORR * dq (16 values, action units per rad/s)
SOFT_LIMIT_FACTOR = 0.9
MAX_TILT_COS = 0.5                # 60 deg
MIN_BASE_Z = 0.20
MAX_BASE_Z = 0.80
MIN_KNEE_Z = 0.03

# ---------------------------------------------------------------- PPO
NUM_STEPS = 24
NUM_EPOCHS = 5
NUM_MINIBATCHES = 4
GAMMA = 0.99
LAM = 0.95
CLIP_PARAM = 0.2
VALUE_COEF = 1.0
ENTROPY_COEF = 0.005
LR_INIT = 1.0e-4
LR_MIN = 1.0e-5
LR_MAX = 3.0e-4
DESIRED_KL = 0.01
MAX_GRAD_NORM = 1.0
EST_LR = 3.0e-5                   # the warm-started estimator only adapts (MK7 used 3e-5; 3e-4 drifted v_hat under the actor)
EST_COEF = {"vel": 1.0, "slip": 0.5, "contact": 0.5, "env": 0.5, "terrain": 0.5}

# ---------------------------------------------------------------- MK9 deploy-time command governor (DeployPolicy, stateless clamps)
GOV_VX_CAP = 3.0                  # set per hardware by the release gate (validation/release_gate.py)
GOV_A_LAT = 2.0                   # |wz| <= GOV_A_LAT / max(|vx|, 0.5)
CRITIC_WARMUP_ITERS = 0

# ---------------------------------------------------------------- per-stage overrides
OVERRIDES = {}


def _apply_overrides() -> None:
    import json
    raw = os.environ.get("MK9_CFG", "").strip()
    if not raw:
        return
    cfg = json.loads(raw) if raw.startswith("{") else json.loads(Path(raw).read_text())
    g = globals()
    for k, v in cfg.items():
        if k.startswith("_"):
            continue
        if k not in g or not k.isupper():
            raise KeyError(f"MK9_CFG: unknown constant {k}")
        if isinstance(g[k], dict) and not g[k]:          # empty default (e.g. REWARD_RAMP): the stage fills it
            g[k] = dict(v)
        elif isinstance(g[k], dict):
            unknown = set(v) - set(g[k])
            if unknown:
                raise KeyError(f"MK9_CFG: {k} has unknown keys {sorted(unknown)}")
            g[k] = {**g[k], **v}
        elif isinstance(g[k], tuple):
            g[k] = tuple(v)
        elif isinstance(g[k], np.ndarray):
            g[k] = np.array(v, dtype=g[k].dtype)
        else:
            g[k] = v
    OVERRIDES.update(cfg)


_apply_overrides()
