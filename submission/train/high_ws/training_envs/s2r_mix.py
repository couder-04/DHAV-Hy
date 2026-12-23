"""Multi-profile S2R mixture sampler and multi-step circular observation delay buffer.

Provides:
  - ``ObsDelayRingBuffer``: circular substep buffer persisting across policy steps
    with per-env episode-boundary clamping/resetting so cross-episode leakage cannot occur.
  - ``S2R_MIX_PROFILES`` & ``MixSampler``: deterministic env_id-partitioned 4-profile
    S2R mixture (off / standard / nominal / tail) with per-env noise/jitter/dropout
    tensors and runtime ``_runtime_s2r_scale`` curriculum support.
"""

from __future__ import annotations

import math
import os
from typing import Any

import torch

PROFILE_NAMES: tuple[str, ...] = ("off", "standard", "nominal", "tail")
OFF_IDX, STANDARD_IDX, NOMINAL_IDX, TAIL_IDX = 0, 1, 2, 3

# 4-profile S2R table aligned with bench/s2r.py:
#   off      : zero delays, zero noise, neutral physics
#   standard : realistic + moderate timing effects (loop_jitter=2 ms, burst=2)
#   nominal  : baseline S2R randomization
#   tail     : moderate-hard tail robustness profile (act up to 30+-3 ms, obs up to 18+-2 ms)
S2R_MIX_PROFILES: dict[str, dict[str, Any]] = {
    "off": {
        "act_delay_ms": (0.0, 0.0),
        "act_jitter_ms": 0.0,
        "obs_delay_ms": (0.0, 0.0),
        "obs_jitter_ms": 0.0,
        "loop_jitter_ms": 0.0,
        "obs_dropout": 0.0,
        "drop_burst": 0,
        "gyro_noise": 0.0,
        "gyro_bias": 0.0,
        "gyro_walk": 0.0,
        "tilt_bias_deg": 0.0,
        "grav_lag_ms": (0.0, 0.0),  # IMU gravity-vector low-pass time constant
        "encoder_bias": 0.0,
        "jpos_noise": 0.0,
        "jpos_quant": 0.0,
        "jvel_noise": 0.0,
        "motor_strength": (1.0, 1.0),
        "motor_strength_global": (1.0, 1.0),
        "kp_scale": (1.0, 1.0),
        "kd_scale": (1.0, 1.0),
        "leg_damping": (0.0, 0.0),
        "leg_friction": (0.0, 0.0),
        "wheel_damping": (0.0, 0.0),
        "wheel_friction": (0.0, 0.0),
        "friction_scale": (1.0, 1.0),
        "rolling_scale": (1.0, 1.0),
        "battery_drop": (0.0, 0.0),
        "battery_ramp_s": 60.0,
        "mass_kg": (0.0, 0.0),
        "com_cm": (0.0, 0.0),
    },
    "standard": {
        "act_delay_ms": (4.0, 14.0),
        "act_jitter_ms": 2.0,
        "obs_delay_ms": (2.0, 8.0),
        "obs_jitter_ms": 2.0,
        "loop_jitter_ms": 2.0,
        "obs_dropout": 0.01,
        "drop_burst": 2,
        "gyro_noise": 0.005,
        "gyro_bias": 0.006,
        "gyro_walk": 0.00002,
        "tilt_bias_deg": 1.0,
        "grav_lag_ms": (10.0, 40.0),  # IMU gravity-vector low-pass time constant
        "encoder_bias": 0.0,
        "jpos_noise": 0.0005,
        "jpos_quant": 0.0002,
        "jvel_noise": 0.04,
        "motor_strength": (0.97, 1.03),
        "motor_strength_global": (0.92, 1.04),
        "kp_scale": (0.97, 1.03),
        "kd_scale": (0.95, 1.05),
        "leg_damping": (0.0, 0.03),
        "leg_friction": (0.0, 0.2),
        "wheel_damping": (0.0, 0.01),
        "wheel_friction": (0.0, 0.06),
        "friction_scale": (0.85, 1.10),
        "rolling_scale": (0.6, 1.4),
        "battery_drop": (0.0, 0.08),
        "battery_ramp_s": 60.0,
        "mass_kg": (-1.0, 1.0),
        "com_cm": (-1.5, 1.5),
    },
    "nominal": {
        "act_delay_ms": (0.0, 20.0),
        "act_jitter_ms": 2.0,
        "obs_delay_ms": (0.0, 10.0),
        "obs_jitter_ms": 0.0,
        "loop_jitter_ms": 0.0,
        "obs_dropout": 0.01,
        "drop_burst": 1,
        "gyro_noise": 0.01,
        "gyro_bias": 0.02,
        "gyro_walk": 0.00002,
        "tilt_bias_deg": 2.0,
        "grav_lag_ms": (0.0, 60.0),  # IMU gravity-vector low-pass time constant
        "encoder_bias": 0.015,
        "jpos_noise": 0.001,
        "jpos_quant": 0.0005,
        "jvel_noise": 0.05,
        "motor_strength": (0.75, 1.05),  # bench leg_kt*voltage spans 0.66-0.93
        "motor_strength_global": (1.0, 1.0),
        "kp_scale": (0.85, 1.10),
        "kd_scale": (0.90, 1.10),
        "leg_damping": (0.0, 0.3),
        "leg_friction": (0.0, 0.3),
        "wheel_damping": (0.0, 0.05),
        "wheel_friction": (0.0, 0.1),
        "friction_scale": (0.85, 1.10),
        "rolling_scale": (0.5, 1.5),
        "battery_drop": (0.0, 0.10),
        "battery_ramp_s": 60.0,
        "mass_kg": (-1.5, 1.5),
        "com_cm": (-2.0, 2.0),
    },
    "tail": {
        "act_delay_ms": (15.0, 30.0),
        "act_jitter_ms": 3.0,
        "obs_delay_ms": (8.0, 18.0),
        "obs_jitter_ms": 2.0,
        "loop_jitter_ms": 2.0,
        "obs_dropout": 0.02,
        "drop_burst": 2,
        "gyro_noise": 0.015,
        "gyro_bias": 0.03,
        "gyro_walk": 0.0005,
        "tilt_bias_deg": 3.0,
        "grav_lag_ms": (20.0, 60.0),  # IMU gravity-vector low-pass time constant
        "encoder_bias": 0.015,
        "jpos_noise": 0.002,
        "jpos_quant": 0.0008,
        "jvel_noise": 0.10,
        "motor_strength": (0.65, 1.00),  # bench leg_kt*voltage spans 0.66-0.93
        "motor_strength_global": (1.0, 1.0),
        "kp_scale": (0.80, 1.15),  # bench kp_scale spans 0.85-1.10
        "kd_scale": (0.88, 1.12),
        "leg_damping": (0.0, 0.4),
        "leg_friction": (0.0, 0.4),
        "wheel_damping": (0.0, 0.07),
        "wheel_friction": (0.0, 0.15),
        "friction_scale": (0.75, 1.10),
        "rolling_scale": (0.5, 2.0),
        "battery_drop": (0.0, 0.12),
        "battery_ramp_s": 60.0,
        "mass_kg": (-2.0, 2.0),
        "com_cm": (-3.0, 3.0),
    },
}

_NEUTRAL_SCALARS = {
    "motor_strength": 1.0,
    "motor_strength_global": 1.0,
    "kp_scale": 1.0,
    "kd_scale": 1.0,
    "friction_scale": 1.0,
    "rolling_scale": 1.0,
}


def get_mix_profiles(zero_keys: tuple[str, ...] | list[str] = ()) -> dict[str, dict[str, Any]]:
    """Return a deep copy of ``S2R_MIX_PROFILES``, optionally zeroing keys in ``zero_keys``."""
    if not zero_keys:
        env_zero = os.environ.get("SF_S2R_ZERO", "").strip()
        zero_keys = [x for x in env_zero.split(",") if x]
    out: dict[str, dict[str, Any]] = {}
    for name, cfg in S2R_MIX_PROFILES.items():
        c = dict(cfg)
        for k in zero_keys:
            if k not in c:
                continue
            neu = _NEUTRAL_SCALARS.get(k, 0.0)
            c[k] = (neu, neu) if isinstance(c[k], tuple) else (0 if isinstance(c[k], int) else float(neu))
        out[name] = c
    return out


def lerp_band(nominal: float, lo: float, hi: float, level: float) -> tuple[float, float]:
    """Linearly interpolate range ``(lo, hi)`` from ``nominal`` at ``level=0`` to full at ``level=1``."""
    s = max(0.0, min(1.0, float(level)))
    return (nominal + s * (lo - nominal), nominal + s * (hi - nominal))


def parse_s2r_mix(spec: str) -> tuple[float, float, float, float]:
    """Parse ``'w_off,w_std,w_nom,w_tail'`` into normalized 4-tuple weights."""
    parts = [p.strip() for p in spec.split(",") if p.strip() != ""]
    if len(parts) != 4:
        raise ValueError(f"--s2r_mix must have 4 comma-separated weights [off,standard,nominal,tail], got {spec!r}")
    vals = [float(p) for p in parts]
    if any(v < 0.0 or not math.isfinite(v) for v in vals):
        raise ValueError(f"--s2r_mix weights must be finite and >= 0, got {vals}")
    total = sum(vals)
    if total <= 0.0:
        raise ValueError(f"--s2r_mix weights must sum to > 0, got {vals}")
    return (vals[0] / total, vals[1] / total, vals[2] / total, vals[3] / total)


def partition_env_counts(num_envs: int, weights: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Deterministically partition ``num_envs`` into exact integer counts summing to ``num_envs``."""
    if num_envs < 0:
        raise ValueError(f"num_envs must be >= 0, got {num_envs}")
    total = sum(weights)
    if total <= 0.0:
        raise ValueError(f"weights must sum to > 0, got {weights}")
    norm = [w / total for w in weights]
    raw = [num_envs * w for w in norm]
    counts = [int(math.floor(x)) for x in raw]
    rem = num_envs - sum(counts)
    if rem > 0:
        order = sorted(range(4), key=lambda i: (raw[i] - counts[i], norm[i]), reverse=True)
        for i in order[:rem]:
            counts[i] += 1
    return (counts[0], counts[1], counts[2], counts[3])


def build_profile_ids(
    num_envs: int,
    weights: tuple[float, float, float, float],
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Build deterministic per-env profile index tensor ordered ``[off, standard, nominal, tail]``."""
    counts = partition_env_counts(num_envs, weights)
    pid = torch.empty(num_envs, dtype=torch.long, device=device)
    start = 0
    for idx, cnt in enumerate(counts):
        if cnt > 0:
            pid[start : start + cnt] = idx
            start += cnt
    return pid


def compute_buffer_steps(
    dt: float,
    s_buf: float,
    profiles: dict[str, dict[str, Any]] | list[dict[str, Any]],
) -> tuple[int, int]:
    """Compute required ``(need_act_steps, max_obs_steps)`` without clamping to ``decimation - 1``."""
    plist = list(profiles.values()) if isinstance(profiles, dict) else list(profiles)
    max_act_ms = 0.0
    max_obs_ms = 0.0
    for p in plist:
        act_hi = float(p["act_delay_ms"][1]) + float(p.get("act_jitter_ms", 0.0)) + float(p.get("loop_jitter_ms", 0.0))
        obs_hi = float(p["obs_delay_ms"][1]) + float(p.get("obs_jitter_ms", 0.0)) + float(p.get("loop_jitter_ms", 0.0))
        max_act_ms = max(max_act_ms, act_hi)
        max_obs_ms = max(max_obs_ms, obs_hi)
    need_act_steps = int(math.ceil(max_act_ms * s_buf * 1e-3 / dt))
    max_obs_steps = int(round(max_obs_ms * s_buf * 1e-3 / dt))
    return need_act_steps, max_obs_steps


class ObsDelayRingBuffer:
    """True multi-step circular ring buffer over physics substeps, persisting across policy steps.

    Capacity is ``max_steps + 1`` so delays ``d in [0, max_steps]`` are supported even when
    ``max_steps >= decimation``. Per-env ``valid_steps`` tracks substeps elapsed since each
    env's last episode reset so delayed reads early in an episode clamp to the oldest frame
    of the current episode and never leak data across episode resets.
    """

    def __init__(self, max_steps: int, num_envs: int, num_joints: int, device: str | torch.device = "cpu") -> None:
        self.max_steps = max(0, int(max_steps))
        self.cap = self.max_steps + 1
        self.num_envs = int(num_envs)
        self.num_joints = int(num_joints)
        self.device = torch.device(device)

        self.q = torch.zeros((self.cap, self.num_envs, self.num_joints), device=self.device, dtype=torch.float32)
        self.dq = torch.zeros((self.cap, self.num_envs, self.num_joints), device=self.device, dtype=torch.float32)
        self.g = torch.zeros((self.cap, self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.w = torch.zeros((self.cap, self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.head: int = 0
        self.valid_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Clear episode history for specified envs (or all envs when ``env_ids is None``)."""
        if env_ids is None:
            self.valid_steps.zero_()
            self.q.zero_()
            self.dq.zero_()
            self.g.zero_()
            self.w.zero_()
            self.head = 0
            return
        if env_ids.dtype == torch.bool:
            if not env_ids.any():
                return
            ids = env_ids.nonzero(as_tuple=False).squeeze(-1)
        else:
            ids = env_ids.to(device=self.device, dtype=torch.long)
            if ids.numel() == 0:
                return
        self.valid_steps[ids] = 0
        self.q[:, ids] = 0.0
        self.dq[:, ids] = 0.0
        self.g[:, ids] = 0.0
        self.w[:, ids] = 0.0

    def push(self, q: torch.Tensor, dq: torch.Tensor, g: torch.Tensor, w: torch.Tensor) -> None:
        """Record one physics substep into the circular buffer and advance ``head``."""
        slot = self.head
        self.q[slot].copy_(q)
        self.dq[slot].copy_(dq)
        self.g[slot].copy_(g)
        self.w[slot].copy_(w)
        self.head = (slot + 1) % self.cap
        self.valid_steps.add_(1).clamp_(max=self.cap)

    def read(self, delay_steps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(w, g, q, dq)`` from ``delay_steps`` substeps ago, clamped to current episode."""
        d_clamped = delay_steps.to(device=self.device, dtype=torch.long).clamp(0, self.max_steps)
        max_avail = (self.valid_steps - 1).clamp_min(0)
        d_eff = torch.minimum(d_clamped, max_avail)
        slots = torch.remainder(self.head - 1 - d_eff, self.cap)
        idx = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        return self.w[slots, idx], self.g[slots, idx], self.q[slots, idx], self.dq[slots, idx]


def init_s2r_env_buffers(env: Any, num_envs: int, device: str | torch.device, profile_ids: torch.Tensor) -> None:
    """Allocate per-env S2R state and fault parameter tensors on ``env``."""
    dev = torch.device(device)
    env._sf_profile_id = profile_ids.to(device=dev, dtype=torch.long)

    env._sf_act_delay_ms = torch.zeros(num_envs, device=dev, dtype=torch.float32)
    env._sf_obs_delay_ms = torch.zeros(num_envs, device=dev, dtype=torch.float32)
    env._sf_obs_delay_steps = torch.zeros(num_envs, device=dev, dtype=torch.long)
    env._sf_act_jitter_ms = torch.zeros(num_envs, device=dev, dtype=torch.float32)
    env._sf_obs_jitter_ms = torch.zeros(num_envs, device=dev, dtype=torch.float32)
    env._sf_loop_jitter_ms = torch.zeros(num_envs, device=dev, dtype=torch.float32)
    env._sf_obs_dropout = torch.zeros(num_envs, device=dev, dtype=torch.float32)
    env._sf_drop_burst = torch.ones(num_envs, device=dev, dtype=torch.long)
    env._sf_gyro_noise = torch.zeros(num_envs, device=dev, dtype=torch.float32)
    env._sf_gyro_walk_std = torch.zeros(num_envs, device=dev, dtype=torch.float32)
    env._sf_jpos_noise = torch.zeros(num_envs, device=dev, dtype=torch.float32)
    env._sf_jpos_quant = torch.zeros(num_envs, device=dev, dtype=torch.float32)
    env._sf_jvel_noise = torch.zeros(num_envs, device=dev, dtype=torch.float32)
    env._sf_grav_lag_ms = torch.zeros(num_envs, device=dev, dtype=torch.float32)
    env._sf_grav_lp = None  # (num_envs, 3) filter state, allocated on first use
    env._sf_grav_lp_step = -1  # policy step at which the state was last advanced

    env._sf_battery_drop = torch.zeros(num_envs, device=dev, dtype=torch.float32)
    env._sf_motor_mean = torch.ones(num_envs, device=dev, dtype=torch.float32)
    env._sf_motor_min = torch.ones(num_envs, device=dev, dtype=torch.float32)
    env._sf_kp_mean = torch.ones(num_envs, device=dev, dtype=torch.float32)
    env._sf_kd_mean = torch.ones(num_envs, device=dev, dtype=torch.float32)
    env._sf_gyro_walk = torch.zeros((num_envs, 3), device=dev, dtype=torch.float32)
    env._sf_drop_left = torch.zeros(num_envs, device=dev, dtype=torch.long)
    env._sf_last_sensed = None
    env._sf_last_sensed_valid = torch.zeros(num_envs, device=dev, dtype=torch.bool)
    env._sf_sensed_cache_key = None
    env._sf_sensed_cache_val = None


def apply_per_env_scalar_params(
    env: Any,
    ids: torch.Tensor,
    profile_list: list[dict[str, Any]],
) -> None:
    """Populate per-env scalar fault/noise/jitter/dropout tensors from ``profile_list`` via ``env._sf_profile_id[ids]``."""
    dev = env.device
    pids = env._sf_profile_id[ids]

    def _tbl(key: str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.tensor([p[key] for p in profile_list], device=dev, dtype=dtype)

    aj = _tbl("act_jitter_ms")
    oj = _tbl("obs_jitter_ms")
    lj = _tbl("loop_jitter_ms")
    env._sf_act_jitter_ms[ids] = aj[pids] + lj[pids]
    env._sf_obs_jitter_ms[ids] = oj[pids] + lj[pids]
    env._sf_loop_jitter_ms[ids] = lj[pids]
    env._sf_obs_dropout[ids] = _tbl("obs_dropout")[pids]
    env._sf_drop_burst[ids] = _tbl("drop_burst", dtype=torch.long)[pids]
    env._sf_gyro_noise[ids] = _tbl("gyro_noise")[pids]
    env._sf_gyro_walk_std[ids] = _tbl("gyro_walk")[pids]
    env._sf_jpos_noise[ids] = _tbl("jpos_noise")[pids]
    env._sf_jpos_quant[ids] = _tbl("jpos_quant")[pids]
    env._sf_jvel_noise[ids] = _tbl("jvel_noise")[pids]
    if hasattr(env, "_sf_grav_lag_ms"):
        gl = torch.tensor([p.get("grav_lag_ms", (0.0, 0.0)) for p in profile_list], device=dev, dtype=torch.float32)[
            pids
        ]
        env._sf_grav_lag_ms[ids] = gl[:, 0] + torch.rand(ids.numel(), device=dev) * (gl[:, 1] - gl[:, 0])


def sample_imu_faults_per_env(
    env: Any,
    ids: torch.Tensor,
    max_tilt_deg: torch.Tensor,
    max_gyro_bias: torch.Tensor,
    s_cur: float,
) -> None:
    """Sample per-env IMU mounting misalignment (RmT, tilt_rad) and constant gyro bias."""
    n = ids.numel()
    if n == 0:
        return
    dev = env.device
    num_envs = env.num_envs
    if not hasattr(env, "_up50_imu_RmT") or env._up50_imu_RmT.shape[0] != num_envs:
        eye = torch.eye(3, device=dev, dtype=torch.float32)
        env._up50_imu_RmT = eye.unsqueeze(0).expand(num_envs, 3, 3).clone()
    if not hasattr(env, "_up50_gyro_bias") or env._up50_gyro_bias.shape[0] != num_envs:
        env._up50_gyro_bias = torch.zeros((num_envs, 3), device=dev, dtype=torch.float32)
    if not hasattr(env, "_up50_imu_tilt_rad") or env._up50_imu_tilt_rad.shape[0] != num_envs:
        env._up50_imu_tilt_rad = torch.zeros((num_envs, 2), device=dev, dtype=torch.float32)

    s_clamped = max(0.0, min(1.0, float(s_cur)))
    tilt_rad_lim = max_tilt_deg.to(device=dev, dtype=torch.float32) * (math.pi / 180.0) * s_clamped
    gb_lim = max_gyro_bias.to(device=dev, dtype=torch.float32) * s_clamped

    active_tilt = tilt_rad_lim > 1e-7
    if active_tilt.any():
        p = (torch.rand(n, device=dev) * 2.0 - 1.0) * tilt_rad_lim
        r = (torch.rand(n, device=dev) * 2.0 - 1.0) * tilt_rad_lim
        p = torch.where(active_tilt, p, torch.zeros_like(p))
        r = torch.where(active_tilt, r, torch.zeros_like(r))
        env._up50_imu_tilt_rad[ids, 0] = p
        env._up50_imu_tilt_rad[ids, 1] = r
        cp, sp = torch.cos(p), torch.sin(p)
        cr, sr = torch.cos(r), torch.sin(r)
        R = torch.zeros((n, 3, 3), device=dev, dtype=torch.float32)
        R[:, 0, 0] = cp
        R[:, 0, 1] = sp * sr
        R[:, 0, 2] = sp * cr
        R[:, 1, 1] = cr
        R[:, 1, 2] = -sr
        R[:, 2, 0] = -sp
        R[:, 2, 1] = cp * sr
        R[:, 2, 2] = cp * cr
        env._up50_imu_RmT[ids] = R.transpose(1, 2)
    else:
        env._up50_imu_tilt_rad[ids] = 0.0
        env._up50_imu_RmT[ids] = torch.eye(3, device=dev, dtype=torch.float32).unsqueeze(0)

    active_gb = gb_lim > 1e-7
    if active_gb.any():
        gb = (torch.rand((n, 3), device=dev) * 2.0 - 1.0) * gb_lim.unsqueeze(1)
        env._up50_gyro_bias[ids] = torch.where(active_gb.unsqueeze(1), gb, torch.zeros_like(gb))
    else:
        env._up50_gyro_bias[ids] = 0.0


def apply_actuator_dr_per_env(
    env: Any,
    ids: torch.Tensor,
    profile_list: list[dict[str, Any]],
    s_cur: float,
) -> None:
    """Vectorized per-env motor_strength (global * per_joint) and kp/kd randomization."""
    n = ids.numel()
    if n == 0:
        return
    dev = env.device
    s_c = max(0.0, min(1.0, float(s_cur)))
    pids = env._sf_profile_id[ids]

    def _band(key: str) -> tuple[torch.Tensor, torch.Tensor]:
        lo_t = torch.tensor([float(p[key][0]) for p in profile_list], device=dev, dtype=torch.float32)[pids]
        hi_t = torch.tensor([float(p[key][1]) for p in profile_list], device=dev, dtype=torch.float32)[pids]
        return (1.0 + s_c * (lo_t - 1.0)).unsqueeze(1), (1.0 + s_c * (hi_t - 1.0)).unsqueeze(1)

    ms_lo, ms_hi = _band("motor_strength")
    mg_lo, mg_hi = _band("motor_strength_global")
    kp_lo, kp_hi = _band("kp_scale")
    kd_lo, kd_hi = _band("kd_scale")

    if not hasattr(env, "_up50_motor_scale") or env._up50_motor_scale.shape[0] != env.num_envs:
        env._up50_motor_scale = torch.ones((env.num_envs, 1), device=dev, dtype=torch.float32)

    g_factor = mg_lo + torch.rand((n, 1), device=dev) * (mg_hi - mg_lo)
    acc_sum = torch.zeros((n, 1), device=dev, dtype=torch.float32)
    acc_cnt = 0
    m_ratios, kp_ratios, kd_ratios = [], [], []

    for act in env.scene["robot"].actuators:
        fl = getattr(act, "force_limit", None)
        dfl = getattr(act, "default_force_limit", None)
        if fl is not None and dfl is not None:
            nj = fl.shape[1]
            pj = ms_lo + torch.rand((n, nj), device=dev) * (ms_hi - ms_lo)
            m_scale = g_factor * pj
            fl[ids] = dfl[ids] * m_scale
            if getattr(act, "saturation_effort", None) is not None and hasattr(act, "_up50_default_sat_effort"):
                act.saturation_effort[ids] = act._up50_default_sat_effort[ids] * m_scale
            if hasattr(act, "_sf_ep_force_limit"):
                act._sf_ep_force_limit[ids] = fl[ids]
                valid_f = dfl[0] > 1e-6
                if valid_f.any():
                    m_ratios.append(act._sf_ep_force_limit[ids][:, valid_f] / dfl[ids][:, valid_f])
            if hasattr(act, "_sf_ep_sat_effort") and getattr(act, "saturation_effort", None) is not None:
                act._sf_ep_sat_effort[ids] = act.saturation_effort[ids]
            acc_sum = acc_sum + m_scale.sum(dim=1, keepdim=True)
            acc_cnt += nj

        stiff = getattr(act, "stiffness", None)
        dstiff = getattr(act, "default_stiffness", None)
        damp = getattr(act, "damping", None)
        ddamp = getattr(act, "default_damping", None)
        if stiff is not None and dstiff is not None:
            nj_k = stiff.shape[1]
            kp_s = kp_lo + torch.rand((n, nj_k), device=dev) * (kp_hi - kp_lo)
            stiff[ids] = dstiff[ids] * kp_s
            valid_kp = dstiff[0] > 1e-6
            if valid_kp.any():
                kp_ratios.append(stiff[ids][:, valid_kp] / dstiff[ids][:, valid_kp])
        if damp is not None and ddamp is not None:
            nj_d = damp.shape[1]
            kd_s = kd_lo + torch.rand((n, nj_d), device=dev) * (kd_hi - kd_lo)
            damp[ids] = ddamp[ids] * kd_s
            valid_kd = ddamp[0] > 1e-6
            if valid_kd.any():
                kd_ratios.append(damp[ids][:, valid_kd] / ddamp[ids][:, valid_kd])

    if acc_cnt > 0:
        env._up50_motor_scale[ids] = acc_sum / float(acc_cnt)
    if m_ratios:
        mr = torch.cat(m_ratios, dim=1)
        env._sf_motor_mean[ids] = mr.mean(dim=1)
        env._sf_motor_min[ids] = mr.min(dim=1).values
    if kp_ratios:
        env._sf_kp_mean[ids] = torch.cat(kp_ratios, dim=1).mean(dim=1)
    if kd_ratios:
        env._sf_kd_mean[ids] = torch.cat(kd_ratios, dim=1).mean(dim=1)


def apply_obs_faults(
    env: Any,
    w_live: torch.Tensor,
    g_live: torch.Tensor,
    q_live: torch.Tensor,
    dq_live: torch.Tensor,
    default_q: torch.Tensor,
    default_dq: torch.Tensor,
    wheel_cols: list[int],
    s_cur: float,
    ep_len: torch.Tensor,
    encoder_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply per-env observation delay, jitter, mount tilt, gyro/encoder noise, and frame-drop bursts."""
    B = env.num_envs
    dev = env.device
    s_c = max(0.0, min(1.0, float(s_cur)))
    w, g, q, dq = w_live, g_live, q_live, dq_live

    ring: ObsDelayRingBuffer | None = getattr(env, "_sf_obs_ring", None)
    if ring is not None:
        rst = ep_len == 0
        if rst.any():
            ring.reset(rst)
        if ring.max_steps > 0 and hasattr(env, "_sf_obs_delay_steps"):
            d = env._sf_obs_delay_steps
            oj = env._sf_obs_jitter_ms * s_c * 1e-3 / float(env.physics_dt)
            oj_int = torch.round(oj).long()
            if (oj_int > 0).any():
                span = (2 * oj_int + 1).float()
                j = torch.floor(torch.rand(B, device=dev) * span).long()
                j = torch.minimum(j, 2 * oj_int) - oj_int
                j = torch.where(oj_int > 0, j, torch.zeros_like(j))
                d = (d + j).clamp(0, ring.max_steps)
            use_del = (d > 0) & (ep_len > 0) & (ring.valid_steps > 0)
            if use_del.any():
                w_del, g_del, q_del, dq_del = ring.read(d)
                m3 = use_del.unsqueeze(1)
                w = torch.where(m3, w_del, w)
                g = torch.where(m3, g_del, g)
                q = torch.where(m3, q_del, q)
                dq = torch.where(m3, dq_del, dq)

    rm_t = getattr(env, "_up50_imu_RmT", None)
    if rm_t is not None:
        w = torch.bmm(rm_t, w.unsqueeze(-1)).squeeze(-1)
        g = torch.bmm(rm_t, g.unsqueeze(-1)).squeeze(-1)

    # IMU gravity low-pass: the real IMU reports gravity from a complementary filter, so the
    # policy sees it late. Same law as the bench (rollout_engine: grav_alpha = policy_dt / grav_lag_s),
    # one update per policy step; a time constant below one policy step is a pass-through.
    lag_ms = getattr(env, "_sf_grav_lag_ms", None)
    if lag_ms is not None:
        st = getattr(env, "_sf_grav_lp", None)
        if st is None or st.shape != g.shape:
            st = g.detach().clone()
            env._sf_grav_lp = st
        fresh = ep_len == 0
        if fresh.any():
            st[fresh] = g[fresh]
        step = int(getattr(env, "common_step_counter", env._sf_grav_lp_step + 1))
        if step != env._sf_grav_lp_step:
            dt_pol = float(getattr(env, "step_dt", 0.02))
            alpha = (dt_pol / (lag_ms * s_c * 1e-3).clamp_min(1e-6)).clamp(max=1.0).unsqueeze(1)
            st.add_(alpha * (g.detach() - st))
            env._sf_grav_lp_step = step
        g = st.clone()

    gb = getattr(env, "_up50_gyro_bias", None)
    if gb is not None:
        w = w + gb

    walk_std = (env._sf_gyro_walk_std * s_c).unsqueeze(1)
    if (walk_std > 0.0).any():
        if (ep_len == 0).any():
            env._sf_gyro_walk[ep_len == 0] = 0.0
        env._sf_gyro_walk = env._sf_gyro_walk + torch.randn_like(w) * walk_std
        w = w + env._sf_gyro_walk

    g_std = (env._sf_gyro_noise * s_c).unsqueeze(1)
    if (g_std > 0.0).any():
        w = w + torch.randn_like(w) * g_std

    if encoder_bias is not None:
        q = q + encoder_bias

    jp_std = (env._sf_jpos_noise * s_c).unsqueeze(1)
    if (jp_std > 0.0).any():
        q = q + torch.randn_like(q) * jp_std

    jp_q = (env._sf_jpos_quant * s_c).unsqueeze(1)
    q_mask = jp_q > 1e-8
    if q_mask.any():
        jq_safe = torch.where(q_mask, jp_q, torch.ones_like(jp_q))
        q_quant = torch.round(q / jq_safe) * jq_safe
        q = torch.where(q_mask, q_quant, q)

    q_rel = (q - default_q).clone()
    if wheel_cols:
        q_rel[:, wheel_cols] = 0.0

    dq_rel = dq - default_dq
    jv_std = (env._sf_jvel_noise * s_c).unsqueeze(1)
    if (jv_std > 0.0).any():
        dq_rel = dq_rel + torch.randn_like(dq_rel) * jv_std

    p_drop = env._sf_obs_dropout * s_c
    left = env._sf_drop_left
    left[ep_len == 0] = 0
    if ((p_drop > 0.0).any() or (left > 0).any()) and env._sf_last_sensed is not None:
        valid_prev = env._sf_last_sensed_valid & (ep_len > 0)
        drop_mask = (torch.rand(B, device=dev) < p_drop) & valid_prev
        nb = env._sf_drop_burst
        if (nb > 1).any() or (left > 0).any():
            cont = (left > 0) & valid_prev
            new_burst = drop_mask & (~cont) & (nb > 1)
            left[cont] -= 1
            if new_burst.any():
                r_b = torch.floor(torch.rand(int(new_burst.sum().item()), device=dev) * nb[new_burst].float()).long()
                left[new_burst] = torch.minimum(r_b, nb[new_burst] - 1)
            drop_mask = drop_mask | cont
        if drop_mask.any():
            m = drop_mask.unsqueeze(1)
            lw, lg, lq, ldq = env._sf_last_sensed
            w = torch.where(m, lw, w)
            g = torch.where(m, lg, g)
            q_rel = torch.where(m, lq, q_rel)
            dq_rel = torch.where(m, ldq, dq_rel)

    env._sf_last_sensed = (w.detach().clone(), g.detach().clone(), q_rel.detach().clone(), dq_rel.detach().clone())
    env._sf_last_sensed_valid[:] = True
    return w, g, q_rel, dq_rel


def compute_priv_bounds(
    weights: tuple[float, float, float, float],
    profiles: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute union normalization bounds over active profiles in the mixture."""
    active = [profiles[PROFILE_NAMES[i]] for i, w in enumerate(weights) if w > 0.0]
    if not active:
        active = [profiles["off"]]

    def _max_hi(k: str, idx: int = 1) -> float:
        return max([float(p[k][idx]) for p in active] + [1e-6])

    def _min_lo(k: str, idx: int = 0) -> float:
        return min(float(p[k][idx]) for p in active)

    ms_lo = min(float(p["motor_strength"][0]) * float(p.get("motor_strength_global", (1.0, 1.0))[0]) for p in active)
    ms_hi = max(float(p["motor_strength"][1]) * float(p.get("motor_strength_global", (1.0, 1.0))[1]) for p in active)
    kp_lo, kp_hi = _min_lo("kp_scale"), max(float(p["kp_scale"][1]) for p in active)
    kd_lo, kd_hi = _min_lo("kd_scale"), max(float(p["kd_scale"][1]) for p in active)
    fs_lo, fs_hi = _min_lo("friction_scale"), max(float(p["friction_scale"][1]) for p in active)
    rs_lo, rs_hi = _min_lo("rolling_scale"), max(float(p["rolling_scale"][1]) for p in active)
    mass_max = max(
        [abs(float(p["mass_kg"][0])) for p in active] + [abs(float(p["mass_kg"][1])) for p in active] + [1e-6]
    )
    com_max = (
        max([abs(float(p["com_cm"][0])) for p in active] + [abs(float(p["com_cm"][1])) for p in active] + [1e-6]) * 0.01
    )

    return {
        "ad_hi": _max_hi("act_delay_ms"),
        "od_hi": _max_hi("obs_delay_ms"),
        "gb_max": max([float(p["gyro_bias"]) for p in active] + [1e-6]),
        "tilt_max": max([math.radians(float(p["tilt_bias_deg"])) for p in active] + [1e-6]),
        "ms_mid": 0.5 * (ms_lo + ms_hi),
        "ms_half": max(0.5 * (ms_hi - ms_lo), 1e-6),
        "kp_mid": 0.5 * (kp_lo + kp_hi),
        "kp_half": max(0.5 * (kp_hi - kp_lo), 1e-6),
        "kd_mid": 0.5 * (kd_lo + kd_hi),
        "kd_half": max(0.5 * (kd_hi - kd_lo), 1e-6),
        "drop_hi": _max_hi("battery_drop"),
        "mass_max": mass_max,
        "com_max": com_max,
        "mu_lo": 0.8 * fs_lo,
        "mu_span": max(0.8 * (fs_hi - fs_lo), 1e-6),
        "leg_damp_hi": _max_hi("leg_damping"),
        "wheel_damp_hi": _max_hi("wheel_damping"),
        "leg_fric_hi": _max_hi("leg_friction"),
        "wheel_fric_hi": _max_hi("wheel_friction"),
        "rol_mid": 0.01 * 0.5 * (rs_lo + rs_hi),
        "rol_half": max(0.01 * 0.5 * (rs_hi - rs_lo), 1e-6),
    }


class MixSampler:
    """Orchestrates deterministic 4-profile S2R mixture sampling across reset and step hooks."""

    def __init__(
        self,
        weights: tuple[float, float, float, float],
        profiles: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.weights = weights
        self.profiles = get_mix_profiles() if profiles is None else profiles
        self.profile_list = [self.profiles[name] for name in PROFILE_NAMES]

    def build_env_profile_ids(self, num_envs: int, device: str | torch.device) -> torch.Tensor:
        return build_profile_ids(num_envs, self.weights, device=device)

    def counts(self, num_envs: int) -> tuple[int, int, int, int]:
        return partition_env_counts(num_envs, self.weights)

    def buffer_steps(self, dt: float, s_buf: float) -> tuple[int, int]:
        active = [self.profiles[PROFILE_NAMES[i]] for i, w in enumerate(self.weights) if w > 0.0]
        if not active:
            active = [self.profiles["off"]]
        return compute_buffer_steps(dt=dt, s_buf=s_buf, profiles=active)

    def sample_io_and_actuators(
        self,
        env: Any,
        ids: torch.Tensor,
        s_cur: float,
        dt: float,
        max_obs_steps: int,
    ) -> None:
        """Sample per-env I/O delays, noise parameters, IMU faults, and actuator DR for ``ids``."""
        if ids.numel() == 0:
            return
        dev = env.device
        pids = env._sf_profile_id[ids]
        s_c = max(0.0, min(1.0, float(s_cur)))

        apply_per_env_scalar_params(env, ids, self.profile_list)

        max_tilt = torch.tensor(
            [float(p["tilt_bias_deg"]) for p in self.profile_list], device=dev, dtype=torch.float32
        )[pids]
        max_gb = torch.tensor([float(p["gyro_bias"]) for p in self.profile_list], device=dev, dtype=torch.float32)[pids]
        sample_imu_faults_per_env(env, ids, max_tilt_deg=max_tilt, max_gyro_bias=max_gb, s_cur=s_c)

        apply_actuator_dr_per_env(env, ids, self.profile_list, s_cur=s_c)

        # Battery sag drop [drop_lo, drop_hi] * s_cur
        bd_lo = (
            torch.tensor([float(p["battery_drop"][0]) for p in self.profile_list], device=dev, dtype=torch.float32)[
                pids
            ]
            * s_c
        )
        bd_hi = (
            torch.tensor([float(p["battery_drop"][1]) for p in self.profile_list], device=dev, dtype=torch.float32)[
                pids
            ]
            * s_c
        )
        env._sf_battery_drop[ids] = bd_lo + torch.rand(ids.numel(), device=dev) * (bd_hi - bd_lo)

        # Reset per-episode runtime state & obs ring buffer
        env._sf_gyro_walk[ids] = 0.0
        env._sf_drop_left[ids] = 0
        env._sf_last_sensed_valid[ids] = False
        env._sf_sensed_cache_key = None
        ring: ObsDelayRingBuffer | None = getattr(env, "_sf_obs_ring", None)
        if ring is not None:
            ring.reset(ids)

        # Action delay base
        ad_lo = (
            torch.tensor([float(p["act_delay_ms"][0]) for p in self.profile_list], device=dev, dtype=torch.float32)[
                pids
            ]
            * s_c
        )
        ad_hi = (
            torch.tensor([float(p["act_delay_ms"][1]) for p in self.profile_list], device=dev, dtype=torch.float32)[
                pids
            ]
            * s_c
        )
        env._sf_act_delay_ms[ids] = ad_lo + torch.rand(ids.numel(), device=dev) * (ad_hi - ad_lo)
        for buf in getattr(env, "_sf_leg_delay_bufs", ()):
            buf._sf_base_steps[ids] = env._sf_act_delay_ms[ids] * 1e-3 / dt

        # Observation delay base
        od_lo = (
            torch.tensor([float(p["obs_delay_ms"][0]) for p in self.profile_list], device=dev, dtype=torch.float32)[
                pids
            ]
            * s_c
        )
        od_hi = (
            torch.tensor([float(p["obs_delay_ms"][1]) for p in self.profile_list], device=dev, dtype=torch.float32)[
                pids
            ]
            * s_c
        )
        env._sf_obs_delay_ms[ids] = od_lo + torch.rand(ids.numel(), device=dev) * (od_hi - od_lo)
        if max_obs_steps > 0:
            env._sf_obs_delay_steps[ids] = (
                torch.round(env._sf_obs_delay_ms[ids] * 1e-3 / dt).long().clamp(0, max_obs_steps)
            )


class WheelVelRamp:
    """Curriculum ramp for per-env wheel DcMotorActuator no-load velocity_limit."""

    def __init__(self, start: float, lo: float, mid: float, hi: float, ramp_iters: int) -> None:
        if not (0.0 < lo <= mid <= hi) or start <= 0.0:
            raise ValueError(f"Invalid wheel_vel_ramp bounds: start={start}, lo={lo}, mid={mid}, hi={hi}")
        if ramp_iters < 0:
            raise ValueError(f"wheel_vel_ramp ramp_iters must be >= 0, got {ramp_iters}")
        self.start = float(start)
        self.lo = float(lo)
        self.mid = float(mid)
        self.hi = float(hi)
        self.ramp_iters = int(ramp_iters)

    def alpha(self, it: int) -> float:
        """Linear ramp progress in [0, 1] for training iteration ``it``."""
        return min(1.0, max(0.0, float(it)) / float(max(self.ramp_iters, 1)))

    def sample(self, it: int, n: int, device: str | torch.device = "cpu") -> torch.Tensor:
        """Sample per-env wheel velocity_limit tensor of shape ``(n,)``."""
        dev = torch.device(device)
        a = self.alpha(it)
        if a <= 0.0:
            return torch.full((n,), self.start, device=dev, dtype=torch.float32)
        u = torch.rand(n, device=dev, dtype=torch.float32)
        w_lo = self.lo + torch.rand(n, device=dev, dtype=torch.float32) * (self.mid - self.lo)
        w_hi = self.mid + torch.rand(n, device=dev, dtype=torch.float32) * (self.hi - self.mid)
        w_tgt = torch.where(u < 0.75, w_lo, w_hi)
        return self.start + a * (w_tgt - self.start)


def parse_wheel_vel_ramp(spec: str) -> WheelVelRamp:
    """Parse ``'start,lo,mid,hi,ramp_iters'`` into a :class:`WheelVelRamp`."""
    parts = [p.strip() for p in spec.split(",") if p.strip() != ""]
    if len(parts) != 5:
        raise ValueError(
            f"--wheel_vel_ramp must have 5 comma-separated values [start,lo,mid,hi,ramp_iters], got {spec!r}"
        )
    start, lo, mid, hi = (float(parts[i]) for i in range(4))
    ramp_iters = int(float(parts[4]))
    return WheelVelRamp(start=start, lo=lo, mid=mid, hi=hi, ramp_iters=ramp_iters)


def _is_wheel_actuator(act: Any) -> bool:
    if bool(getattr(act, "is_wheel", False)):
        return True
    tnames = getattr(act, "_target_names", None) or ()
    if any("wheel" in str(nm) for nm in tnames):
        return True
    cfg = getattr(act, "cfg", None)
    exprs = getattr(cfg, "target_names_expr", ()) if cfg is not None else ()
    return any("wheel" in str(p) for p in exprs)


def apply_wheel_vel_limit(
    env: Any,
    ids: torch.Tensor,
    vel_limits: torch.Tensor,
    default_start: float = 45.0,
) -> None:
    """Store ``env._sf_wheel_vel_max[ids]`` and mutate wheel actuator velocity limits in-place."""
    num_envs = int(env.num_envs)
    dev = env.device
    buf = getattr(env, "_sf_wheel_vel_max", None)
    if buf is None or not torch.is_tensor(buf) or buf.shape != (num_envs,):
        buf = torch.full((num_envs,), float(default_start), device=dev, dtype=torch.float32)
        env._sf_wheel_vel_max = buf

    if ids.numel() == 0:
        return
    vals = vel_limits.to(device=dev, dtype=torch.float32).view(-1)
    buf[ids] = vals

    robot = env.scene["robot"]
    for act in robot.actuators:
        if not _is_wheel_actuator(act):
            continue
        vlm = getattr(act, "velocity_limit_motor", None)
        if torch.is_tensor(vlm):
            vlm[ids] = vals.unsqueeze(1).to(device=vlm.device, dtype=vlm.dtype)
        vl = getattr(act, "velocity_limit", None)
        if torch.is_tensor(vl):
            vl[ids] = vals.unsqueeze(1).to(device=vl.device, dtype=vl.dtype)
