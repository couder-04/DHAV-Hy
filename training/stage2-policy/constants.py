"""Constants and specification for Stage 2 Guesser architecture and training."""

from __future__ import annotations

# Single-step observation dimensions and breakdown (total: 60)
ONE_STEP_OBS_DIM = 60

OBS_INDICES = {
    "cmd": (0, 3),          # cmd_vx, cmd_vy, cmd_wz (3)
    "gyro": (3, 6),         # base angular velocity * 0.25 (3)
    "gravity": (6, 9),      # projected gravity vector (3)
    "joint_pos": (9, 25),   # joint position error qrel (16)
    "joint_vel": (25, 41),  # joint velocity * 0.05 (16)
    "last_action": (41, 57),# last action applied (16)
    "pose_cmd": (57, 60),   # pose deviation command (3)
}

# 18 Ground-Truth Target Quantities
TARGET_NAMES = [
    "vx",             # 0: base linear velocity x (m/s)
    "vy",             # 1: base linear velocity y (m/s)
    "vz",             # 2: base linear velocity z (m/s)
    "height",         # 3: base height relative to ground (m)
    "contact_FL",     # 4: front-left contact (0 or 1)
    "contact_FR",     # 5: front-right contact (0 or 1)
    "contact_RL",     # 6: rear-left contact (0 or 1)
    "contact_RR",     # 7: rear-right contact (0 or 1)
    "slip_FL",        # 8: front-left wheel slip ratio [0, 1]
    "slip_FR",        # 9: front-right wheel slip ratio [0, 1]
    "slip_RL",        # 10: rear-left wheel slip ratio [0, 1]
    "slip_RR",        # 11: rear-right wheel slip ratio [0, 1]
    "grip",           # 12: terrain friction coefficient mu
    "payload",        # 13: added base mass (kg)
    "slope",          # 14: terrain slope / inclination (rad or tan theta)
    "motor_strength", # 15: actuator torque capability scale factor [0.8, 1.2]
    "push_x",         # 16: external disturbance force x (N)
    "push_y",         # 17: external disturbance force y (N)
]

NUM_TARGETS = len(TARGET_NAMES)  # 18

TARGET_GROUPS = {
    "Body Velocity & Motion": ["vx", "vy", "vz", "height"],
    "Wheel Contacts": ["contact_FL", "contact_FR", "contact_RL", "contact_RR"],
    "Wheel Slips": ["slip_FL", "slip_FR", "slip_RL", "slip_RR"],
    "Terrain & Robot Dynamics": ["grip", "payload", "slope", "motor_strength", "push_x", "push_y"],
}

# Target to index mapping
TARGET_NAME_TO_IDX = {name: i for i, name in enumerate(TARGET_NAMES)}

# Supported history depths for ablation studies
SUPPORTED_HISTORY_DEPTHS = (6, 25, 50)
DEFAULT_MAX_HISTORY = 50

# Hardware joint constants
DEFAULT_JOINT_POS = [
    0.0, 0.65, -1.44, 0.0,
    0.0, 0.65, -1.44, 0.0,
    0.0, 0.87, -1.37528, 0.0,
    0.0, 0.87, -1.37528, 0.0,
]
WHEEL_RADIUS = 0.086
TRACK_WIDTH = 0.3952

