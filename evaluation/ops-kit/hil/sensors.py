"""Sensor imperfections, applied by the Mac (the robot body) to the raw readings it sends to the Pi.

Profiles
  clean    no change (compare with plain sim2sim)
  train    (default) the policy's own training noise from its deploy.yaml: uniform per packet on gyro (or the
           GyroNoiseModelCfg white + bias + walk model when the yaml names it), joint
           position and joint velocity; the projected-gravity noise becomes a small random roll/pitch tilt of the
           IMU orientation (the Pi computes gravity from it); plus a constant per-joint encoder offset per run when
           joint_pos_rel is `biased` (size: encoder_bias)
  nominal | realistic | hard
           the sensor part of dark/sf28_full/bench/s2r.py RANGES: gyro white noise + bias + random walk, IMU mounting
           tilt (gravity and gyro axes), encoder noise + quantisation, joint velocity noise, dropped frames.
           Its simulated delays are NOT used: in this setup the delays are real.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

SENSOR_DT = 0.005
POLICY_DT = 0.02


def _s2r_ranges() -> dict:
    root = Path(__file__).resolve().parents[2]
    p = root / "sim2real_bench" / "s2r.py"
    if not p.exists():
        p = root / "dark" / "sf28_full" / "bench" / "s2r.py"
    spec = importlib.util.spec_from_file_location("_s2r_ranges", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.RANGES


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(b):
    c, s = np.cos(b), np.sin(b)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _R_to_quat(R):
    w = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
    x = np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2.0
    y = np.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2.0
    z = np.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2.0
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def _tilted(quat_wxyz, R_body):
    """Orientation the IMU reports when its frame is rotated by R_body relative to the base:
    sensed gravity = R_body @ true gravity (body frame)."""
    return _R_to_quat(_quat_to_R(np.asarray(quat_wxyz, np.float64)) @ R_body.T)


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def imu_quat(quat_wxyz, gravity) -> np.ndarray:
    """The orientation an IMU reports: the body relative to the frame whose "down" is gravity.

    A slope is modelled by tilting gravity over a flat floor (organizer_parity.apply_slope_gravity, the official
    package's slope_deg / side_deg). The simulator's own body quaternion is then relative to the FLOOR, and reads
    level while the robot stands on a 25 deg ramp. A real IMU measures gravity: it reads 25 deg. The Pi turns the
    quaternion it is sent into projected gravity with a fixed (0, 0, -1), so the quaternion has to be the one the
    IMU would give: q_imu = q_g^-1 * q_body, where q_g is the smallest rotation taking (0, 0, -1) to the gravity
    direction. With untilted gravity the input is returned unchanged (bit-identical flat runs).
    """
    q = np.asarray(quat_wxyz, np.float64)
    g = np.asarray(gravity, np.float64).reshape(3)
    n = float(np.linalg.norm(g))
    if n < 1e-9 or (g[0] == 0.0 and g[1] == 0.0 and g[2] < 0.0):
        return q
    u = g / n
    axis = np.array([u[1], -u[0], 0.0])              # (0, 0, -1) x u
    s, c = float(np.linalg.norm(axis)), float(-u[2])
    if s < 1e-12:
        if c > 0:
            return q
        axis, s = np.array([1.0, 0.0, 0.0]), 1.0     # gravity straight up: half a turn about x
    half = 0.5 * np.arctan2(s, c)
    qg_inv = np.concatenate([[np.cos(half)], -axis / s * np.sin(half)])
    out = _qmul(qg_inv, q)
    return out / np.linalg.norm(out)


def imu_tilt_deg(quat_wxyz, gravity) -> float:
    """Angle between the body's up axis and "up" as the IMU sees it (what the Pi's projected gravity encodes)."""
    R = _quat_to_R(imu_quat(quat_wxyz, gravity))
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))


class Accelerometer:
    """What an accelerometer bolted to the base reads: proper acceleration, a_linear - g, in body axes.

    MuJoCo has no accelerometer in these models, so this differences the base's world velocity and band-limits the
    result, which is what the real part does anyway. The output is what an AHRS mistakes for "down" while the robot
    is launching off the line or braking at the end of the 100 m.

    `gravity` is the simulator's gravity vector (model.opt.gravity). On a slope modelled by tilted gravity the part
    reads that tilted vector, as it would on the real ramp; set_gravity() follows a slope applied after start-up.
    """

    def __init__(self, cutoff_hz: float = 100.0, g: float = 9.81, gravity=None):
        self.cutoff_hz = max(0.0, float(cutoff_hz))
        self.g_w = np.array([0.0, 0.0, -float(g)])
        if gravity is not None:
            self.set_gravity(gravity)
        self.reset()

    def set_gravity(self, gravity) -> None:
        self.g_w = np.asarray(gravity, np.float64).reshape(3).copy()

    def reset(self) -> None:
        self._t = None
        self._v = None
        self._a = np.zeros(3)

    def frame(self, t: float, lin_vel_w, R) -> np.ndarray:
        v = np.asarray(lin_vel_w, np.float64)
        t = float(t)
        if self._t is not None and t > self._t:
            raw = (v - self._v) / (t - self._t)
            if self.cutoff_hz > 0:
                dt = t - self._t
                rc = 1.0 / (2.0 * np.pi * self.cutoff_hz)
                alpha = dt / (rc + dt)
                self._a = self._a + alpha * (raw - self._a)
            else:
                self._a = raw
        if self._t is None or t > self._t:
            self._t, self._v = t, v.copy()
        return np.asarray(R, np.float64).T @ (self._a - self.g_w)


def vib_from_speed(lin_vel, full_speed: float = 5.0) -> float:
    """Ride roughness 0..1 from the robot's speed: standing still is smooth, flat out rattles."""
    return float(min(1.0, np.linalg.norm(np.asarray(lin_vel, np.float64)) / max(1e-6, full_speed)))


class HardwareIO:
    """What sits between the joints / IMU and the onboard computer, besides sensor noise.

    The bench hands the policy MuJoCo's exact state. The robot cannot (imp.txt lines 37, 41, 44):

      encoder_zero_bias  a per-joint homing offset fixed at power-up: the robot's idea of its own stance is off
      can_groups /       the 16 motors do not latch on the same microsecond. Each bus group's reply is a little
      can_skew_ms        old, by a fixed amount per power-up, so the "snapshot" is actually smeared in time
      can_drop_prob      one motor's reply goes missing and that joint alone repeats its previous value
      dq_from_encoder    joint velocity is not measured: it is differenced from quantised encoder counts and
                         low-passed, so it is noisy and lags the truth (which is why kd cannot be raised far)
      ahrs_kp / ahrs_ki  attitude is not ground truth either: a complementary filter fuses the gyro with the
                         accelerometer, and an accelerometer reads a_linear - g. Under the hard launch and the
                         hard stop of a 100 m dash its idea of "down" tilts, and the filter follows it part way
      gyro_vib /         wheel and foot impact shake, scaled by the caller's `vib` (0 standing, 1 flat out)
      accel_vib
    """

    def __init__(self, seed: int = 0, encoder_zero_bias: float = 0.0, can_groups: int = 4, can_skew_ms: float = 0.0,
                 can_drop_prob: float = 0.0, dq_from_encoder: bool = False, dq_filter_hz: float = 40.0,
                 ahrs_kp: float = 0.0, ahrs_ki: float = 0.0, gyro_vib: float = 0.0, accel_vib: float = 0.0,
                 n_joints: int = 16):
        self.n = int(n_joints)
        self.rng = np.random.default_rng([int(seed), 4411])
        self.encoder_zero_bias = max(0.0, float(encoder_zero_bias))
        self.can_groups = max(1, int(can_groups))
        self.can_skew_ms = max(0.0, float(can_skew_ms))
        self.can_drop_prob = min(1.0, max(0.0, float(can_drop_prob)))
        self.dq_from_encoder = bool(dq_from_encoder)
        self.dq_filter_hz = max(0.0, float(dq_filter_hz))
        self.ahrs_kp = max(0.0, float(ahrs_kp))
        self.ahrs_ki = max(0.0, float(ahrs_ki))
        self.gyro_vib = max(0.0, float(gyro_vib))
        self.accel_vib = max(0.0, float(accel_vib))
        self.reset()

    @property
    def active(self) -> bool:
        return bool(self.encoder_zero_bias or self.can_skew_ms or self.can_drop_prob or self.dq_from_encoder
                    or self.ahrs_kp or self.gyro_vib or self.accel_vib)

    def reset(self) -> None:
        """Power-up: redraw the homing offsets and the bus skew, forget every filter and buffer."""
        self.q_zero = (self.rng.uniform(-self.encoder_zero_bias, self.encoder_zero_bias, self.n)
                       if self.encoder_zero_bias > 0 else np.zeros(self.n))
        edges = np.linspace(0, self.n, self.can_groups + 1).astype(int)
        self.group_of = np.zeros(self.n, int)
        for gi in range(self.can_groups):
            self.group_of[edges[gi]:edges[gi + 1]] = gi
        skew = (self.rng.uniform(0.0, self.can_skew_ms, self.can_groups) / (SENSOR_DT * 1e3)
                if self.can_skew_ms > 0 else np.zeros(self.can_groups))
        self.skew_frac = np.clip(skew[self.group_of], 0.0, 1.0)
        self._prev_in = None
        self._prev_out_q = None
        self._prev_out_dq = None
        self._dq_filt = None
        self._aq = None
        self._ai = np.zeros(3)
        self.drops = 0

    def _ahrs(self, quat_true, gyro, accel_b):
        if self._aq is None:                     # powered up level and standing still: the filter has converged
            self._aq = np.asarray(quat_true, np.float64).copy()
        q = self._aq
        up_est = _quat_to_R(q).T @ np.array([0.0, 0.0, 1.0])     # where the filter thinks "up" is, in body axes
        a = np.asarray(accel_b, np.float64)
        n = float(np.linalg.norm(a))
        e = np.cross(a / n, up_est) if n > 1e-6 else np.zeros(3)
        self._ai += e * SENSOR_DT
        w = np.asarray(gyro, np.float64) + self.ahrs_kp * e + self.ahrs_ki * self._ai
        q = q + 0.5 * _qmul(q, np.array([0.0, w[0], w[1], w[2]])) * SENSOR_DT
        self._aq = q / np.linalg.norm(q)
        return self._aq.copy()

    def apply(self, q, dq, quat_wxyz, gyro, accel_b=None, vib: float = 0.0):
        """One 5 ms motor/IMU frame as the onboard computer receives it."""
        if not self.active:
            return q, dq, quat_wxyz, gyro
        q_in = np.asarray(q, np.float64) + self.q_zero
        dq_in = np.asarray(dq, np.float64)
        gyro = np.asarray(gyro, np.float64).copy()
        quat = np.asarray(quat_wxyz, np.float64)

        f = self.skew_frac
        if self._prev_in is not None and np.any(f > 0):   # each bus group's reply blends this frame and the last
            q = (1.0 - f) * q_in + f * self._prev_in[0]
            dq = (1.0 - f) * dq_in + f * self._prev_in[1]
        else:
            q, dq = q_in.copy(), dq_in.copy()
        self._prev_in = (q_in.copy(), dq_in.copy())

        if self.can_drop_prob > 0 and self._prev_out_q is not None:
            miss = self.rng.random(self.n) < self.can_drop_prob
            if miss.any():
                self.drops += int(miss.sum())
                q = np.where(miss, self._prev_out_q, q)
                dq = np.where(miss, self._prev_out_dq, dq)

        if self.dq_from_encoder:
            if self._prev_out_q is None:
                self._dq_filt = np.zeros(self.n)     # power-up: no previous count to difference against
            else:
                raw = (q - self._prev_out_q) / SENSOR_DT
                if self.dq_filter_hz > 0:
                    rc = 1.0 / (2.0 * np.pi * self.dq_filter_hz)
                    alpha = SENSOR_DT / (rc + SENSOR_DT)
                    self._dq_filt = self._dq_filt + alpha * (raw - self._dq_filt)
                else:
                    self._dq_filt = raw
            dq = self._dq_filt.copy()
        self._prev_out_q, self._prev_out_dq = q.copy(), dq.copy()

        if self.gyro_vib > 0 and vib > 0:
            gyro = gyro + self.rng.normal(0.0, self.gyro_vib * float(vib), 3)
        if self.ahrs_kp > 0 and accel_b is not None:
            a = np.asarray(accel_b, np.float64)
            if self.accel_vib > 0 and vib > 0:
                a = a + self.rng.normal(0.0, self.accel_vib * float(vib), 3)
            quat = self._ahrs(quat, gyro, a)
        return q, dq, quat, gyro


class SensorModel:
    def __init__(self, profile: str, deploy_cfg: dict, seed: int | None = None, encoder_bias: float = 0.0,
                 imu_cutoff_hz: float = 0.0, hw: HardwareIO | None = None, **hw_kw):
        self.profile = profile
        self.rng = np.random.default_rng(seed)
        self.encoder_bias = float(encoder_bias)
        self.imu_cutoff_hz = max(0.0, float(imu_cutoff_hz))
        self.hw = hw if hw is not None else HardwareIO(seed=seed or 0, **hw_kw)
        obs = {o["name"]: o for o in (deploy_cfg or {}).get("observations", [])}

        def rng_of(name):
            n = (obs.get(name) or {}).get("noise") or {}
            return (float(n["n_min"]), float(n["n_max"])) if "n_min" in n else None
        self.n_gyro = rng_of("base_ang_vel")
        # GyroNoiseModelCfg (dark/sf28_full/.../mdp/gyro_noise.py): Gaussian white + per-run bias + clamped walk.
        # deploy.yaml records only the type, so the trainer's defaults apply unless the yaml carries the fields.
        gn = (obs.get("base_ang_vel") or {}).get("noise") or {}
        self.gyro_model = None
        if gn.get("type") == "GyroNoiseModelCfg":
            self.gyro_model = {"sigma": float(gn.get("sigma", 0.015)), "bias": float(gn.get("bias", 0.01)),
                               "walk": float(gn.get("walk", 0.0003)), "walk_max": float(gn.get("walk_max", 0.02))}
        self.n_q = rng_of("joint_pos_rel")
        self.n_dq = rng_of("joint_vel_rel")
        g = rng_of("projected_gravity")
        self.max_tilt = float(np.arcsin(min(max(abs(g[0]), abs(g[1])), 1.0))) if g else 0.0
        self.biased = bool(((obs.get("joint_pos_rel") or {}).get("params") or {}).get("biased", False))

        if profile in ("clean", "train"):
            self.P = None
        else:
            ranges = _s2r_ranges()
            if profile not in ranges:
                raise ValueError(f"unknown sensor profile {profile!r}: clean, train, {', '.join(ranges)}")
            self.P = dict(ranges[profile])
        self.new_run()

    def new_run(self) -> None:
        """Per-run constants: encoder offsets (train), gyro bias + mounting tilt (s2r profiles), hardware power-up."""
        self.hw.reset()
        self.q_bias = (self.rng.uniform(-self.encoder_bias, self.encoder_bias, 16)
                       if (self.profile == "train" and self.biased and self.encoder_bias > 0) else np.zeros(16))
        self.last = None
        self.pkt = 0
        self.hold_pkts = 0
        self.steps_per_pol = max(1, int(round(POLICY_DT / SENSOR_DT)))
        self.walk = np.zeros(3)
        self.filt_gyro = None
        self.filt_quat = None
        self.gyro_bias = np.zeros(3)
        if self.profile == "train" and self.gyro_model:
            self.gyro_bias = self.rng.uniform(-1.0, 1.0, 3) * self.gyro_model["bias"]
        if self.P is not None:
            P = self.P
            self.gyro_bias = self.rng.uniform(*P["gyro_bias"], 3) if isinstance(P["gyro_bias"], tuple) \
                else np.full(3, float(P["gyro_bias"]))
            ta, tb = np.radians(self.rng.uniform(*P["tilt_bias_deg"], 2))
            self.R_mis = _ry(tb) @ _rx(ta)
            self.walk = np.zeros(3)

    def _filter_imu(self, quat: np.ndarray, gyro: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.imu_cutoff_hz <= 0.0:
            return quat, gyro.astype(np.float32)
        rc = 1.0 / (2.0 * np.pi * self.imu_cutoff_hz)
        alpha = SENSOR_DT / (rc + SENSOR_DT)
        g = np.asarray(gyro, np.float64)
        q = np.asarray(quat, np.float64)
        self.filt_gyro = g.copy() if self.filt_gyro is None else (self.filt_gyro + alpha * (g - self.filt_gyro))
        if self.filt_quat is None:
            self.filt_quat = q.copy()
        else:
            q_in = -q if float(np.dot(self.filt_quat, q)) < 0.0 else q
            qf = self.filt_quat + alpha * (q_in - self.filt_quat)
            self.filt_quat = qf / np.linalg.norm(qf)
        return self.filt_quat.copy(), self.filt_gyro.astype(np.float32)

    def _finish(self, q, dq, quat, gyro, accel_b, vib):
        q, dq, quat, gyro = self.hw.apply(q, dq, quat, gyro, accel_b=accel_b, vib=vib)
        fq, fg = self._filter_imu(quat, gyro)
        return q.astype(np.float32), dq.astype(np.float32), fq, fg

    def apply(self, q, dq, quat_wxyz, gyro, accel_b=None, vib: float = 0.0):
        """True readings in -> what the sensors report (new arrays).

        `accel_b` is what an accelerometer bolted to the base would read (body frame, a_linear - g) and `vib` is
        0..1 of ride roughness; both are only used when the hardware IMU model is switched on.
        """
        q = np.asarray(q, np.float64)
        dq = np.asarray(dq, np.float64)
        quat = np.asarray(quat_wxyz, np.float64)
        gyro = np.asarray(gyro, np.float64)
        if self.profile == "clean":
            return self._finish(q, dq, quat.copy(), gyro, accel_b, vib)
        r = self.rng
        if self.profile == "train":
            if self.gyro_model:
                gm = self.gyro_model
                # walk step is per control step in training; scale so drift per second matches at the sensor rate
                self.walk = np.clip(self.walk + r.normal(0.0, gm["walk"] * np.sqrt(SENSOR_DT / POLICY_DT), 3),
                                    -gm["walk_max"], gm["walk_max"])
                gyro = gyro + r.normal(0.0, gm["sigma"], 3) + self.gyro_bias + self.walk
            elif self.n_gyro:
                gyro = gyro + r.uniform(*self.n_gyro, 3)
            if self.n_q:
                q = q + r.uniform(*self.n_q, 16)
            q = q + self.q_bias
            if self.n_dq:
                dq = dq + r.uniform(*self.n_dq, 16)
            if self.max_tilt > 0:
                a, b = r.uniform(-self.max_tilt, self.max_tilt, 2)
                quat = _tilted(quat, _ry(b) @ _rx(a))
            return self._finish(q, dq, quat, gyro, accel_b, vib)

        P = self.P
        idx = self.pkt
        self.pkt += 1
        if self.last is not None:
            if self.hold_pkts > 0:
                self.hold_pkts -= 1
                return self.last
            if idx % self.steps_per_pol == 0 and r.random() < float(P.get("obs_dropout", 0.0)):
                b_max = max(1, int(P.get("obs_drop_burst", 1)))
                b = int(r.integers(1, b_max + 1))
                self.hold_pkts = b * self.steps_per_pol - 1
                return self.last
        # s2r's walk step is per policy step; scale to the sensor rate so drift per second is the same
        self.walk += r.normal(0.0, P["gyro_walk"] * np.sqrt(SENSOR_DT / POLICY_DT), 3)
        gyro = self.R_mis @ gyro + self.gyro_bias + self.walk + r.normal(0.0, P["gyro_noise"], 3)
        quat = _tilted(quat, self.R_mis)
        q = q + r.normal(0.0, P["jpos_noise"], 16)
        if P["jpos_quant"] > 0:
            q = np.round(q / P["jpos_quant"]) * P["jpos_quant"]
        dq = dq + r.normal(0.0, P["jvel_noise"], 16)
        self.last = self._finish(q, dq, quat, gyro, accel_b, vib)
        return self.last
