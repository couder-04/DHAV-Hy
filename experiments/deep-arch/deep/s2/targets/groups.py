"""Group target names and label settings used in Stage 2 experiments."""

WHEEL_NAMES = ["FL", "FR", "RL", "RR"]
JOINT_NAMES = [
    f"{leg}_{joint}" for leg in WHEEL_NAMES for joint in ("hip", "thigh", "calf", "wheel")
]

FALL_HORIZON_S = {"fall_h05": 0.5, "fall_h10": 1.0}

# The combined guess list is the starting set for the O6 experiments.
E13_GUESSES = (
    ["vx", "vy", "vz", "height"]
    + [f"contact_{wheel}" for wheel in WHEEL_NAMES]
    + [f"slip_{wheel}" for wheel in WHEEL_NAMES]
    + ["grip", "payload", "slope", "motor", "push_recent"]
    + [f"use_{joint}" for joint in JOINT_NAMES]
    + ["cmd_delay_ms", "obs_delay_ms"]
)
NEW_CANDIDATES = [
    "vx_com",
    "vy_com",
    "rolling",
    "sinkage",
    "stickiness",
    "air_drag",
    "side_slope",
    "drop_recent",
    "tick_s",
    "resistance",
    "payload_z",
    "saturated",
    "bus_sag",
    "battery_r",
] + [f"slip_flag_{wheel}" for wheel in WHEEL_NAMES]
DEFAULT_GUESSES = E13_GUESSES + NEW_CANDIDATES

# M2 uses the lower bound until the first evidence event, then the
# actual value. M1 uses the actual value throughout and M3 uses the
# always-visible margin.
LABEL_MODES = {
    "grip": {"M1": "grip", "M2": "grip_bound", "M3": "grip_margin"},
    "motor": {"M1": "motor", "M2": "motor_bound", "M3": "torque_headroom"},
}

# Floors in each head's label units reflect label resolution or noise.
# This bounds the NLL gain from predicting a repeated nominal value.
SIGMA_FLOOR = {
    # speeds, m/s: 1 cm/s, far below the speed differences any later stage acts on
    "vx": 0.01,
    "vy": 0.01,
    "vz": 0.01,
    "vx_com": 0.01,
    "vy_com": 0.01,
    **{f"slip_{wheel}": 0.01 for wheel in WHEEL_NAMES},
    "height": 0.002,  # m: ray height over terrain; contact penetration is ~mm
    "grip": 0.005,  # mu, ratio
    "payload": 0.05,  # kg
    "payload_z": 0.005,  # m (range -0.03..0.21)
    "slope": 0.1,
    "side_slope": 0.1,  # degrees
    "motor": 0.005,  # kt x voltage, ratio
    "rolling": 0.005,  # c_r, ratio (range 0..0.34)
    "sinkage": 0.001,  # m: 1 mm
    "stickiness": 0.05,  # N (surface stick_n, range 0..9)
    "air_drag": 0.005,  # C_d A, m^2 (range 0..0.25)
    "resistance": 0.005,  # c_r + drag / (m g), ratio
    "grip_margin": 0.005,  # G4 (D54): friction left, ratio; floor as the other ratios (29 Nov)
    "torque_headroom": 0.005,  # G4 (D54): 1 - max torque use, ratio; floor as the other ratios
    "cmd_delay_ms": 1.0,
    "obs_delay_ms": 1.0,  # ms
    "tick_s": 0.001,  # s: 1 ms on a 14-26 ms period
    "bus_sag": 0.001,  # ratio, typically 0.95 to 1.0
    "battery_r": 0.0005,  # ohm (range 0.02..0.05)
    **{f"use_{joint}": 0.005 for joint in JOINT_NAMES},  # |tau| / limit, ratio
}
