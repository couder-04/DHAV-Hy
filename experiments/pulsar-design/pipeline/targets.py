"""Every true value collect.py records, in column order: its kind and which later stage reads it.

kind "gauss": an amount, guessed as mean mu and spread sigma (Gaussian NLL).
kind "bern":  a yes/no, guessed as a probability p (cross-entropy, class-weighted).
kind "aux":   recorded for labels, slices and checks, not guessed by default.

Which guesses stay is decision O6 (open). DEFAULT_GUESSES is E13's list plus the new candidates, as a
starting set for the experiments, not a choice.
"""
JOINTS = [f"{l}_{j}" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
WHEELS = ["FL", "FR", "RL", "RR"]

TRUTHS = (
    [("vx", "gauss", "S3 S4"), ("vy", "gauss", "S3 S4"), ("vz", "gauss", "S4"), ("height", "gauss", "S3 S4")]
    # whole-robot centre-of-mass velocity on the level heading: speed over ground without the base's pitch surge
    # (the old lunge read up to +0.6 m/s more at the base than at the CoM; superspeed sprint README, 23 Nov)
    + [("vx_com", "gauss", "S3 S4"), ("vy_com", "gauss", "S3 S4")]
    + [(f"contact_{w}", "bern", "S4") for w in WHEELS]
    + [(f"slip_{w}", "gauss", "S3") for w in WHEELS]
    + [(f"slip_flag_{w}", "bern", "S3") for w in WHEELS]                # |slip| > 0.3 m/s
    + [("grip", "gauss", "S3"), ("payload", "gauss", "S3 S4"), ("payload_z", "gauss", "S4"),
       ("slope", "gauss", "S3 S4"), ("side_slope", "gauss", "S3 S4"), ("motor", "gauss", "S3"),
       ("rolling", "gauss", "S3"), ("sinkage", "gauss", "S3 S4"), ("stickiness", "gauss", "S4"),
       ("air_drag", "gauss", "S3"), ("resistance", "gauss", "S3"),
       ("cmd_delay_ms", "gauss", "S4"), ("obs_delay_ms", "gauss", "S4"), ("tick_s", "gauss", "S4"),
       ("bus_sag", "gauss", "S3"), ("battery_r", "gauss", "S3")]
    + [("push_recent", "bern", "S4 S5"), ("drop_recent", "bern", "S4 S5"), ("saturated", "bern", "S3 S5")]
    + [(f"use_{j}", "gauss", "S3 S5") for j in JOINTS]                  # |tau| / torque limit at this speed
    # labels for M2 / M3 and slices (not guessed by default)
    + [(f"mu_used_{w}", "aux", "") for w in WHEELS]                     # |F_t| / F_n under each wheel
    + [("grip_bound", "aux", ""), ("motor_bound", "aux", ""),            # running lower bounds (M2)
       ("grip_margin", "aux", ""), ("torque_headroom", "aux", ""),       # always-visible versions (M3)
       ("fall", "aux", ""), ("leg_hit", "aux", ""), ("probe_active", "aux", ""),
       ("event_slip", "aux", ""), ("event_saturation", "aux", ""), ("event_action_step", "aux", "")]
)
NAMES = [t[0] for t in TRUTHS]      # collect.py writes exactly these columns, in this order
INDEX = {n: i for i, n in enumerate(NAMES)}

# Derived labels: made by dataset.labels from the recorded columns and the episode clock, never recorded.
# fall_hXX = 1 if a fall (tilt or low height, not a blow-up) comes within H s, 0 if the whole window [t, t + H]
# was seen with no fall, NaN if the episode ends first or is a blow-up (verify/train.md rank 9).
DERIVED = [("fall_h05", "bern", "S5"), ("fall_h10", "bern", "S5")]
FALL_HORIZON_S = {"fall_h05": 0.5, "fall_h10": 1.0}
FALL_HEADS = [t[0] for t in DERIVED]

KIND = {t[0]: t[1] for t in TRUTHS + DERIVED}
READER = {t[0]: t[2] for t in TRUTHS + DERIVED}

E13_GUESSES = (["vx", "vy", "vz", "height"] + [f"contact_{w}" for w in WHEELS] + [f"slip_{w}" for w in WHEELS]
               + ["grip", "payload", "slope", "motor", "push_recent"] + [f"use_{j}" for j in JOINTS]
               + ["cmd_delay_ms", "obs_delay_ms"])
NEW_CANDIDATES = ["vx_com", "vy_com", "rolling", "sinkage", "stickiness", "air_drag", "side_slope", "drop_recent",
                  "tick_s", "resistance", "payload_z", "saturated", "bus_sag", "battery_r"] \
    + [f"slip_flag_{w}" for w in WHEELS]
DEFAULT_GUESSES = E13_GUESSES + NEW_CANDIDATES

# Label modes for the values that are often invisible (thread on s2-what, 23 Nov; open, compared by test):
#   M1 the true value | M2 the lower bound until the first event, then the true value | M3 an always-visible margin
LABEL_MODES = {
    "grip": {"M1": "grip", "M2": "grip_bound", "M3": "grip_margin"},
    "motor": {"M1": "motor", "M2": "motor_bound", "M3": "torque_headroom"},
}

# Lower bound on a gauss head's sigma, in PHYSICAL units (the head's label units): about the label's resolution
# or noise, so a head sure of a piled nominal value cannot gain more than log(sd / floor) nats on it (verify/train.md
# rank 4: the global floor log s >= -7 in standard units let one "nominal" head gain ~7 nats). guesser.Cfg.sigma_floor
# takes these per head (config order); the loss clamps log s >= log(floor / y_s).
SIGMA_FLOOR = {
    # speeds, m/s: 1 cm/s, far below the speed differences any later stage acts on
    "vx": 0.01, "vy": 0.01, "vz": 0.01, "vx_com": 0.01, "vy_com": 0.01,
    **{f"slip_{w}": 0.01 for w in WHEELS},
    "height": 0.002,            # m: ray height over terrain; contact penetration is ~mm
    "grip": 0.005,              # mu, ratio
    "payload": 0.05,            # kg
    "payload_z": 0.005,         # m (range -0.03..0.21)
    "slope": 0.1, "side_slope": 0.1,   # DEGREES (collect.py truths uses np.degrees): 0.1 deg = 0.0017 rad
    "motor": 0.005,             # kt x voltage, ratio
    "rolling": 0.005,           # c_r, ratio (range 0..0.34)
    "sinkage": 0.001,           # m: 1 mm
    "stickiness": 0.05,         # N (surface stick_n, range 0..9)
    "air_drag": 0.005,          # C_d A, m^2 (range 0..0.25)
    "resistance": 0.005,        # c_r + drag / (m g), ratio
    "cmd_delay_ms": 1.0, "obs_delay_ms": 1.0,   # ms
    "tick_s": 0.001,            # s: 1 ms on a 14-26 ms period
    "bus_sag": 0.001,           # ratio: sag lives in 0.95..1.0 on nearly all rows, so 0.005 would hide it
    "battery_r": 0.0005,        # ohm (range 0.02..0.05)
    **{f"use_{j}": 0.005 for j in JOINTS},       # |tau| / limit, ratio
}
