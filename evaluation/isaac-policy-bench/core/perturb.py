"""The policy's own "nominal" sim-to-real profile, as pure numpy.

Values are the `nominal` column of one policy authors' SIM2REAL_ASSUMPTIONS table (section 2; the profile their policy was
promoted against). They are the policy authors' hardware-class estimates, not measurements of the robot. The "ideal"
profile is all zeros / ones. One profile object is sampled per episode from a seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

NOMINAL = {
    "action_delay_ms": (0.0, 20.0), "action_jitter_ms": 2.0, "obs_delay_ms": (0.0, 10.0),
    "imu_delay_extra_ms": (0.0, 5.0), "frame_dropout": 0.01, "burst_dropout_max": 3,
    "step_overrun_prob": 0.005,
    "gyro_noise_std": 0.010, "gyro_bias": 0.020, "gyro_walk_per_sqrt_step": 2e-5, "tilt_deg": 2.0,
    "proj_grav_noise": 0.02, "imu_accel_leak": 0.01,
    "joint_pos_noise": 0.001, "joint_pos_quant": 0.0005, "joint_pos_bias": 0.02, "joint_vel_noise": 0.05,
    "strength": (0.85, 1.05), "kp_err": 0.10, "kd_err": 0.10, "battery_sag": (0.0, 0.10), "sag_time_s": 60.0,
    "torque_lag_ms": (0.0, 3.0), "pd_vel_lpf_hz": (80.0, 200.0), "backlash_deg": (0.0, 0.5),
    "joint_compliance": (0.0, 0.0005),
    "leg_damping": (0.0, 0.30), "leg_friction": (0.0, 0.30), "wheel_damping": (0.0, 0.05),
    "wheel_friction": (0.0, 0.10), "ground_friction_scale": (0.85, 1.10), "rolling_scale": (0.5, 1.5),
    "mass_err_kg": 1.5, "com_err_m": 0.02,
}

# Measured on Raspberry Pi 4 Model B (PI_OS_BUDGET_REPORT.md, 2026-12-05, performance governor, 1 thread):
RPI4 = {"action_delay_ms": (5.5, 8.5), "action_jitter_ms": 1.5, "frame_dropout": 0.0}


@dataclass
class Perturbation:
    name: str = "ideal"
    action_delay_s: float = 0.0
    action_jitter_s: float = 0.0
    obs_delay_s: float = 0.0
    imu_delay_extra_s: float = 0.0       # additional IMU bus delay on top of joint obs_delay_s (asynchronous buses)
    frame_dropout: float = 0.0
    burst_dropout_max: int = 1           # consecutive frames dropped when a dropout triggers (1 = single-frame)
    step_overrun_prob: float = 0.0       # probability a 50 Hz compute step overruns and holds previous action
    gyro_noise_std: float = 0.0
    gyro_bias: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gyro_walk: float = 0.0
    tilt_rot: np.ndarray = field(default_factory=lambda: np.eye(3))
    proj_grav_noise: float = 0.0         # stochastic noise std on projected_gravity (AHRS/vibration noise)
    imu_accel_leak: float = 0.0          # linear-accel leak into projected_gravity (s^2/m; AHRS tilt error under accel)
    joint_pos_noise: float = 0.0
    joint_pos_quant: float = 0.0
    joint_pos_bias: np.ndarray = field(default_factory=lambda: np.zeros(16))   # per-joint encoder homing/zero offset (rad)
    joint_vel_noise: float = 0.0
    strength: np.ndarray = field(default_factory=lambda: np.ones(16))
    kp_scale: np.ndarray = field(default_factory=lambda: np.ones(16))
    kd_scale: np.ndarray = field(default_factory=lambda: np.ones(16))
    battery_sag: float = 0.0
    sag_time_s: float = 60.0
    torque_lag_s: float = 0.0            # first-order motor current-loop lag (s); 0 = instantaneous
    pd_vel_lpf_hz: float = 0.0           # inner 1 kHz PD velocity low-pass cutoff (Hz); 0 = unfiltered
    backlash_rad: float = 0.0            # half-width of gear backlash deadband on leg joints (rad)
    joint_compliance: float = 0.0        # rad / (N.m) transmission flex on leg encoders
    extra_damping: np.ndarray = field(default_factory=lambda: np.zeros(16))
    extra_friction: np.ndarray = field(default_factory=lambda: np.zeros(16))
    ground_friction_scale: float = 1.0
    rolling_scale: float = 1.0
    mass_err_kg: float = 0.0
    com_err_m: np.ndarray = field(default_factory=lambda: np.zeros(3))
    payload_kg: float = 0.0              # explicit carried payload (added to mass_err_kg)
    payload_com_z_m: float = 0.05        # vertical COM rise per 10 kg payload when payload_kg > 0
    deploy_noise_mult: float = 0.0       # x the uniform observation noise of the policy's deploy.yaml (the author's benchmark applies 1.0 by default)

    @property
    def is_ideal(self) -> bool:
        return self.name == "ideal"

    def torque_scale(self, t: float) -> np.ndarray:
        """Per-joint multiplier on the torque envelope: motor strength x battery sag growing linearly over sag_time."""
        sag = self.battery_sag * min(max(t / self.sag_time_s, 0.0), 1.0)
        return self.strength * (1.0 - sag)


# One-factor profiles: "one:key=value[;key=value]" = ideal with ONLY these knobs set, to an exact value (no random draw).
# Values are in the same units as NOMINAL (ms, rad/s, deg, kg, m, unitless scales). Used by scripts/factor_sweep.py.
ONE_KEYS = ("action_delay_ms", "action_jitter_ms", "obs_delay_ms", "imu_delay_extra_ms", "frame_dropout",
            "burst_dropout_max", "step_overrun_prob", "gyro_noise_std", "gyro_bias", "gyro_walk",
            "tilt_deg", "proj_grav_noise", "imu_accel_leak", "joint_pos_noise", "joint_pos_quant", "joint_pos_bias",
            "joint_vel_noise", "strength", "kp_scale", "kd_scale", "battery_sag",
            "torque_lag_ms", "pd_vel_lpf_hz", "backlash_deg", "backlash_rad", "joint_compliance",
            "leg_damping", "leg_friction", "wheel_damping", "wheel_friction", "ground_friction_scale", "rolling_scale",
            "mass_err_kg", "payload_kg", "com_x_m", "com_y_m", "com_z_m", "deploy_noise")


def _tilt_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    cx, cy, cz = np.cos(np.deg2rad([rx_deg, ry_deg, rz_deg]))
    sx, sy, sz = np.sin(np.deg2rad([rx_deg, ry_deg, rz_deg]))
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def parse_one(name: str) -> dict:
    kv = {}
    for part in name[4:].split(";"):
        k, v = part.split("=")
        if k not in ONE_KEYS:
            raise ValueError(f"unknown factor {k!r}; known: {ONE_KEYS}")
        kv[k] = float(v)
    return kv


def make_one_factor(name: str, is_wheel) -> Perturbation:
    kv = parse_one(name)
    is_wheel = np.asarray(is_wheel, dtype=bool)
    p = Perturbation(name=name)
    g = kv.get
    p.action_delay_s = g("action_delay_ms", 0.0) / 1e3
    p.action_jitter_s = g("action_jitter_ms", 0.0) / 1e3
    p.obs_delay_s = g("obs_delay_ms", 0.0) / 1e3
    p.imu_delay_extra_s = g("imu_delay_extra_ms", 0.0) / 1e3
    p.frame_dropout = g("frame_dropout", 0.0)
    p.burst_dropout_max = max(int(round(g("burst_dropout_max", 1.0))), 1)
    p.step_overrun_prob = g("step_overrun_prob", 0.0)
    p.gyro_noise_std = g("gyro_noise_std", 0.0)
    p.gyro_bias = np.full(3, g("gyro_bias", 0.0))
    p.gyro_walk = g("gyro_walk", 0.0)
    t = g("tilt_deg", 0.0)
    p.tilt_rot = _tilt_matrix(t, t, 0.0)                    # IMU mounting error: the same angle about x and y
    p.proj_grav_noise = g("proj_grav_noise", 0.0)
    p.imu_accel_leak = g("imu_accel_leak", 0.0)
    p.joint_pos_noise = g("joint_pos_noise", 0.0)
    p.joint_pos_quant = g("joint_pos_quant", 0.0)
    p.joint_pos_bias = np.where(is_wheel, 0.0, g("joint_pos_bias", 0.0))
    p.joint_vel_noise = g("joint_vel_noise", 0.0)
    p.strength = np.full(16, g("strength", 1.0))
    p.kp_scale = np.full(16, g("kp_scale", 1.0))
    p.kd_scale = np.full(16, g("kd_scale", 1.0))
    p.battery_sag = g("battery_sag", 0.0)
    p.torque_lag_s = g("torque_lag_ms", 0.0) / 1e3
    p.pd_vel_lpf_hz = g("pd_vel_lpf_hz", 0.0)
    p.backlash_rad = float(g("backlash_rad", 0.0) / 2.0) if "backlash_rad" in kv else float(np.deg2rad(g("backlash_deg", 0.0)))
    p.joint_compliance = g("joint_compliance", 0.0)
    p.extra_damping = np.where(is_wheel, g("wheel_damping", 0.0), g("leg_damping", 0.0))
    p.extra_friction = np.where(is_wheel, g("wheel_friction", 0.0), g("leg_friction", 0.0))
    p.ground_friction_scale = g("ground_friction_scale", 1.0)
    p.rolling_scale = g("rolling_scale", 1.0)
    p.mass_err_kg = g("mass_err_kg", 0.0)
    p.payload_kg = g("payload_kg", 0.0)
    p.com_err_m = np.array([g("com_x_m", 0.0), g("com_y_m", 0.0), g("com_z_m", 0.0)])
    p.deploy_noise_mult = g("deploy_noise", 0.0)
    return p


# Parameter groups of the nominal draw, for attribution: "nomdrop:g1,g2" = the nominal draw for this seed with those groups set to
# ideal; "nomonly:g1,g2" = ideal with only those groups taken from the same nominal draw.
GROUPS = {
    "action_delay": ("action_delay_s",), "action_jitter": ("action_jitter_s",), "obs_delay": ("obs_delay_s",),
    "imu_delay_extra": ("imu_delay_extra_s",), "frame_dropout": ("frame_dropout", "burst_dropout_max"),
    "step_overrun": ("step_overrun_prob",),
    "gyro_noise": ("gyro_noise_std",), "gyro_bias": ("gyro_bias",), "gyro_walk": ("gyro_walk",),
    "imu_tilt": ("tilt_rot",), "proj_grav_noise": ("proj_grav_noise", "imu_accel_leak"),
    "joint_pos_noise": ("joint_pos_noise",), "joint_pos_quant": ("joint_pos_quant",),
    "joint_pos_bias": ("joint_pos_bias",), "joint_vel_noise": ("joint_vel_noise",),
    "strength": ("strength",), "kp_err": ("kp_scale",), "kd_err": ("kd_scale",),
    "battery_sag": ("battery_sag",), "torque_lag": ("torque_lag_s",), "pd_vel_lpf": ("pd_vel_lpf_hz",),
    "backlash": ("backlash_rad",), "joint_compliance": ("joint_compliance",), "joint_damping_friction": ("extra_damping", "extra_friction"),
    "ground_friction": ("ground_friction_scale",), "rolling": ("rolling_scale",), "mass": ("mass_err_kg",), "com": ("com_err_m",),
}


def _nominal_split(name: str, seed: int, is_wheel):
    import copy
    mode, groups = name.split(":", 1)
    gl = [g for g in groups.split(",") if g]
    for g in gl:
        if g not in GROUPS:
            raise ValueError(f"unknown group {g!r}; known: {sorted(GROUPS)}")
    nom = make_profile("nominal", seed, is_wheel)
    ide = Perturbation(name=name)
    out = copy.deepcopy(nom if mode == "nomdrop" else ide)
    out.name = name
    src = ide if mode == "nomdrop" else nom
    for g in gl:
        for f in GROUPS[g]:
            setattr(out, f, copy.deepcopy(getattr(src, f)))
    if mode == "nomdrop":
        out.sag_time_s = nom.sag_time_s
    return out


def make_profile(name: str, seed: int, is_wheel) -> Perturbation:
    """``ideal``, ``rpi4``, ``nominal``, ``rpi4+nominal`` or ``one:key=value;...``; per-episode draws are reproducible from ``seed``."""
    if name == "ideal":
        return Perturbation(name="ideal")
    if name == "rpi4":
        rng = np.random.default_rng(seed)
        return Perturbation(
            name="rpi4",
            action_delay_s=float(rng.uniform(*RPI4["action_delay_ms"])) / 1e3,
            action_jitter_s=RPI4["action_jitter_ms"] / 1e3,
            frame_dropout=RPI4["frame_dropout"],
        )
    if name == "rpi4+nominal":
        p = make_profile("nominal", seed, is_wheel)
        rng = np.random.default_rng(seed + 1)
        p.name = "rpi4+nominal"
        p.action_delay_s = float(rng.uniform(*RPI4["action_delay_ms"])) / 1e3
        p.action_jitter_s = RPI4["action_jitter_ms"] / 1e3
        return p
    if name.startswith("one:"):
        return make_one_factor(name, is_wheel)
    if name.startswith(("nomdrop:", "nomonly:")):
        return _nominal_split(name, seed, is_wheel)
    if name != "nominal":
        raise ValueError(f"profile must be 'ideal', 'rpi4', or 'nominal', got {name!r}")
    rng = np.random.default_rng(seed)
    P = NOMINAL
    is_wheel = np.asarray(is_wheel, dtype=bool)
    u = lambda lohi: float(rng.uniform(*lohi))  # noqa: E731
    tilt = np.deg2rad(rng.uniform(-P["tilt_deg"], P["tilt_deg"], 3))
    cx, cy, cz = np.cos(tilt)
    sx, sy, sz = np.sin(tilt)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    leg_d, leg_f = u(P["leg_damping"]), u(P["leg_friction"])
    wh_d, wh_f = u(P["wheel_damping"]), u(P["wheel_friction"])
    return Perturbation(
        name="nominal", action_delay_s=u(P["action_delay_ms"]) / 1e3, action_jitter_s=P["action_jitter_ms"] / 1e3,
        obs_delay_s=u(P["obs_delay_ms"]) / 1e3, imu_delay_extra_s=u(P["imu_delay_extra_ms"]) / 1e3,
        frame_dropout=P["frame_dropout"], burst_dropout_max=int(P["burst_dropout_max"]),
        step_overrun_prob=P["step_overrun_prob"],
        gyro_noise_std=P["gyro_noise_std"], gyro_bias=rng.uniform(-P["gyro_bias"], P["gyro_bias"], 3),
        gyro_walk=P["gyro_walk_per_sqrt_step"], tilt_rot=Rz @ Ry @ Rx,
        proj_grav_noise=P["proj_grav_noise"], imu_accel_leak=P["imu_accel_leak"],
        joint_pos_noise=P["joint_pos_noise"], joint_pos_quant=P["joint_pos_quant"],
        joint_pos_bias=np.where(is_wheel, 0.0, rng.uniform(-P["joint_pos_bias"], P["joint_pos_bias"], 16)),
        joint_vel_noise=P["joint_vel_noise"],
        strength=rng.uniform(*P["strength"], 16), kp_scale=1 + rng.uniform(-P["kp_err"], P["kp_err"], 16),
        kd_scale=1 + rng.uniform(-P["kd_err"], P["kd_err"], 16), battery_sag=u(P["battery_sag"]),
        sag_time_s=P["sag_time_s"], torque_lag_s=u(P["torque_lag_ms"]) / 1e3,
        pd_vel_lpf_hz=u(P["pd_vel_lpf_hz"]), backlash_rad=float(np.deg2rad(u(P["backlash_deg"]))),
        extra_damping=np.where(is_wheel, wh_d, leg_d),
        extra_friction=np.where(is_wheel, wh_f, leg_f), ground_friction_scale=u(P["ground_friction_scale"]),
        rolling_scale=u(P["rolling_scale"]), mass_err_kg=float(rng.uniform(-P["mass_err_kg"], P["mass_err_kg"])),
        com_err_m=rng.uniform(-P["com_err_m"], P["com_err_m"], 3))


def describe(p: Perturbation) -> dict:
    """The drawn hardware values of one episode, in readable units (written next to every episode's metrics)."""
    f = lambda a: [float(np.min(a)), float(np.max(a))] if np.size(a) > 1 else float(a)  # noqa: E731
    R = p.tilt_rot
    return {"action_delay_ms": p.action_delay_s * 1e3, "action_jitter_ms": p.action_jitter_s * 1e3, "obs_delay_ms": p.obs_delay_s * 1e3,
            "imu_delay_extra_ms": p.imu_delay_extra_s * 1e3, "frame_dropout": p.frame_dropout,
            "burst_dropout_max": p.burst_dropout_max, "step_overrun_prob": p.step_overrun_prob,
            "gyro_noise_std": p.gyro_noise_std, "gyro_bias_rad_s": [float(x) for x in p.gyro_bias],
            "gyro_walk": p.gyro_walk, "imu_tilt_deg": [float(np.degrees(np.arctan2(R[2, 1], R[2, 2]))), float(np.degrees(-np.arcsin(np.clip(R[2, 0], -1, 1)))),
                                                         float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))],
            "proj_grav_noise": p.proj_grav_noise, "imu_accel_leak": p.imu_accel_leak,
            "joint_pos_noise": p.joint_pos_noise, "joint_pos_quant": p.joint_pos_quant,
            "joint_pos_bias_min_max": f(p.joint_pos_bias), "joint_vel_noise": p.joint_vel_noise,
            "strength_min_max": f(p.strength), "kp_scale_min_max": f(p.kp_scale), "kd_scale_min_max": f(p.kd_scale),
            "battery_sag_at_60s": p.battery_sag, "torque_lag_ms": p.torque_lag_s * 1e3,
            "pd_vel_lpf_hz": p.pd_vel_lpf_hz, "backlash_deg": float(np.rad2deg(p.backlash_rad)),
            "extra_damping_Nms_legs_wheels": [float(p.extra_damping[0]), float(p.extra_damping[3])],
            "extra_friction_Nm_legs_wheels": [float(p.extra_friction[0]), float(p.extra_friction[3])],
            "ground_friction_scale": p.ground_friction_scale, "rolling_scale": p.rolling_scale,
            "mass_err_kg": p.mass_err_kg, "payload_kg": p.payload_kg,
            "com_err_cm_xyz": [float(x) * 100 for x in p.com_err_m]}


class SensorCorruptor:
    """Applies the profile's sensor effects to the clean state, once per policy step."""

    def __init__(self, p: Perturbation, seed: int, deploy_noise: dict | None = None, is_wheel=None):
        self.p = p
        self.amps = deploy_noise            # {"base_ang_vel": a, "projected_gravity": a, "joint_pos_rel": a, "joint_vel_rel": a} from deploy.yaml
        self.is_wheel = None if is_wheel is None else np.asarray(is_wheel, dtype=bool)
        self.rng = np.random.default_rng(seed + 7919)
        self.walk = np.zeros(3)
        self.last = None
        self._drop_rem = 0
        self._backlash_q = None

    def reset(self):
        self.walk[:] = 0.0
        self.last = None
        self._drop_rem = 0
        self._backlash_q = None

    def __call__(self, ang_vel_b, proj_grav, q, dq, lin_accel_b=None, tau=None):
        p = self.p
        if p.is_ideal:
            return ang_vel_b, proj_grav, q, dq
        if p.deploy_noise_mult > 0.0 and self.amps:                      # uniform per-term noise exactly as the author's benchmark applies it
            m, a = p.deploy_noise_mult, self.amps
            u = lambda amp, n: self.rng.uniform(-amp * m, amp * m, n)  # noqa: E731
            w_ = np.asarray(ang_vel_b) + u(a["base_ang_vel"], 3)
            g_ = np.asarray(proj_grav) + u(a["projected_gravity"], 3)
            qn_ = np.asarray(q) + u(a["joint_pos_rel"], len(q)) * (0.0 if self.is_wheel is None else (~self.is_wheel))
            dq_ = np.asarray(dq) + u(a["joint_vel_rel"], len(dq))
            self.last = (w_, g_, qn_, dq_)
            return self.last
        if self.last is not None:
            if self._drop_rem > 0:
                self._drop_rem -= 1
                return self.last
            if p.frame_dropout > 0.0 and self.rng.random() < p.frame_dropout:
                bmax = max(int(p.burst_dropout_max), 1)
                self._drop_rem = int(self.rng.integers(0, bmax)) if bmax > 1 else 0
                return self.last                                   # dropped frame (or burst): previous reading repeats
        self.walk += p.gyro_walk * self.rng.standard_normal(3)
        w = p.tilt_rot @ np.asarray(ang_vel_b) + p.gyro_bias + self.walk + p.gyro_noise_std * self.rng.standard_normal(3)
        g = p.tilt_rot @ np.asarray(proj_grav)
        if p.imu_accel_leak > 0.0 and lin_accel_b is not None:
            # AHRS linear-acceleration tilt contamination: horizontal accel leaks into perceived gravity vector
            g = g + p.imu_accel_leak * (p.tilt_rot @ np.asarray(lin_accel_b, dtype=np.float64))
        if p.proj_grav_noise > 0.0:
            g = g + p.proj_grav_noise * self.rng.standard_normal(3)
        if p.proj_grav_noise > 0.0 or (p.imu_accel_leak > 0.0 and lin_accel_b is not None):
            gn = float(np.linalg.norm(g))
            if gn > 1e-6:
                g = g / gn
        qn = np.asarray(q, dtype=np.float64).copy()
        leg_mask = np.ones(len(qn), dtype=bool) if self.is_wheel is None else (~self.is_wheel)
        if p.backlash_rad > 0.0:
            half = p.backlash_rad
            if self._backlash_q is None:
                self._backlash_q = qn.copy()
            else:
                diff = qn - self._backlash_q
                self._backlash_q = np.where(leg_mask, np.where(diff > half, qn - half, np.where(diff < -half, qn + half, self._backlash_q)), qn)
            qn = self._backlash_q.copy()
        if p.joint_compliance > 0.0 and tau is not None:
            qn = qn + np.where(leg_mask, p.joint_compliance * np.asarray(tau, dtype=np.float64), 0.0)
        qn = qn + p.joint_pos_bias + p.joint_pos_noise * self.rng.standard_normal(len(q))
        if p.joint_pos_quant > 0:
            qn = np.round(qn / p.joint_pos_quant) * p.joint_pos_quant
        dqn = np.asarray(dq) + p.joint_vel_noise * self.rng.standard_normal(len(dq))
        self.last = (w, g, qn, dqn)
        return self.last


class DelayLine:
    """Ring buffer of the last targets at the physics rate; ``get(n)`` returns the value pushed n steps ago
    (clamped to the oldest stored). Used for the action delay, whose length can change from step to step (jitter)."""

    def __init__(self, max_delay_steps: int, dim: int):
        self.cap = int(max_delay_steps) + 1
        self.dim = dim
        self.buf: list[np.ndarray] = []

    def push(self, x):
        self.buf.append(np.asarray(x, dtype=np.float64).copy())
        if len(self.buf) > self.cap:
            self.buf.pop(0)

    def get(self, n: int):
        n = min(max(int(n), 0), len(self.buf) - 1)
        return self.buf[-1 - n]
