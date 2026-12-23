"""Suite profiles: what changes between suite versions besides the scenarios.

A profile fixes the physics rules the reference evaluator applies on top of a
policy's own ``deploy.yaml``:

* ``v1``   - the original release. The policy's declared actuator limits are
  used as-is (the starter declares a 14 Nm / 45 rad/s wheel); terrain friction
  patches use contact priority 1, which MuJoCo resolves with the wheel's own
  priority-1 geoms by taking the element-wise *max* (so the v1 low-friction
  patches actually ran at the wheel's 0.8). Kept bit-for-bit for reproducibility.
* ``v1.1`` - the organiser's evaluation rules:
  - hardware torque caps hip/thigh 40, knee 80, wheel 40 Nm and velocity caps
    hip/thigh 19, knee 9.5, wheel 40 rad/s. The effective torque limit is the
    smaller of the policy's ``deploy.yaml`` value and the hardware cap; the
    hardware cap also replaces the robot MJCF's actuator ``ctrlrange`` /
    ``actuatorfrcrange`` so the MJCF cannot silently impose a lower one.
    Wheel velocity targets are clipped to +-40 rad/s and the DC-motor
    torque-speed curve uses no-load speeds of at most 19 / 19 / 9.5 / 40 rad/s;
  - the policy must run at 50 Hz (``policy_dt`` 0.02 s);
  - the observation history is filled with the current observation at reset
    (``history_init="current"``; configurable);
  - terrain friction patches use contact priority 2 so the patch value, not
    the wheel's, governs the contact;
  - RC-style scenarios give commands as fractions 0..1 of ``vx_max`` /
    ``vy_max`` / ``wz_max`` (see ``CommandLimits``);
  - leg-leg contacts reduce the score (``LEG_COLLISION_PENALTY``).
* ``v1.2`` - the benchmark scenarios (envsuite.scenarios_v12) on the v1.1
  physics rules, plus:
  - evaluation seeds 0, 1 and 2 for every scenario (``episodes=3``);
  - a fall is a tilt (|roll| or |pitch|) of 70 deg **or more** (v1 / v1.1: more than 70);
  - each seed draws small sensor noise (``SENSOR_NOISE``, Gaussian, on the
    observed angular velocity, projected gravity, joint positions and joint
    velocities) and a +-0.02 rad initial leg-joint perturbation, so the three
    seeds differ; seed 0 is not noise-free;
  - per-step 50 Hz logs (envsuite.steplog) and the section-5 selection block
    (envsuite.selection) in results.json.
* ``v1.2.1`` - the v1.2 scenarios and physics with two changed defaults:
  - full-stick forward command ``vx_max`` 5.0 m/s (v1.1 / v1.2: 3.0) when
    neither the policy's deploy.yaml nor config.yaml declares one, and the dash
    speed term normalised by the same 5.0 m/s (``dash_ref_speed``; v1.1 / v1.2:
    3.5), so a faster dash keeps earning credit up to the RC full stick;
  - the observation history is filled with the nominal standing observation at
    reset (``history_init="standing"``: H-1 standing frames plus the first real
    frame), because the dash and every trial start from standing.
* ``v1.2.2`` - the v1.2.1 scenarios; the wheel motor curve keeps the deploy
  no-load speed (``wheel_no_load_from_deploy``).
* ``v1.2.3`` - the v1.2.2 scenarios on the measured robot (``plant="p50"``):
  the P50 leg torque-speed curve and a 14 N.m / 34 rad/s wheel replace the
  linear DC law of the policy's deploy.yaml. See ``envsuite.plant``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from . import normalise_suite, suite_env_ids

# Organiser hardware limits, per leg (hip, thigh, calf/knee, wheel).
HW_TORQUE_NM = (40.0, 40.0, 80.0, 40.0)
HW_VELOCITY_RADS = (19.0, 19.0, 9.5, 40.0)
POLICY_HZ = 50.0

# Fallback command limits used to turn RC fractions (0..1) into m/s, rad/s
# when neither the policy's deploy.yaml nor config.yaml declares them.
# DEFAULT_VX_MAX is the latest suite's value (v1.2.1: 5.0 m/s, the RC full
# stick; provisional until confirmed). It is above the no-slip wheel speed at
# the 40 rad/s cap (0.086 m wheel radius -> 3.44 m/s), so it is a command
# ceiling, not a reachable speed. v1.1 / v1.2 keep LEGACY_VX_MAX (3.0).
DEFAULT_VX_MAX = 5.0
LEGACY_VX_MAX = 3.0
DEFAULT_VY_MAX = 0.5
DEFAULT_WZ_MAX = 1.0
# Average 100 m speed that earns the full dash speed term. v1.2.1 ties it to
# DEFAULT_VX_MAX; v1.1 / v1.2 keep LEGACY_DASH_REF_SPEED.
DASH_REF_SPEED = DEFAULT_VX_MAX
LEGACY_DASH_REF_SPEED = 3.5

HISTORY_INIT_CHOICES = ("standing", "current", "zeros", "deploy")
"""History fill at reset: ``standing`` = H-1 copies of the nominal standing
observation (default joint positions, zero velocities and actions, gravity
straight down, zero commands) followed by the first real frame; ``current`` =
the first real frame repeated H times; ``zeros`` = H-1 zero frames then the
first frame; ``deploy`` = whatever the policy's deploy.yaml says."""


@dataclass(frozen=True)
class SuiteProfile:
    version: str
    env_ids: tuple[str, ...]
    manifest_file: str
    hw_limits: bool
    hw_torque_nm: tuple[float, ...] | None
    hw_velocity_rads: tuple[float, ...] | None
    friction_priority: int
    require_policy_hz: float | None
    history_init_default: str
    leg_collision_penalty: bool
    tilt_inclusive: bool = False
    """v1.2: |roll| or |pitch| >= 70 deg is a fall (older suites: > 70)."""
    sensor_noise: tuple[tuple[str, float], ...] = ()
    """v1.2: per-seed Gaussian observation noise std, by observation term."""
    init_jitter_rad: float = 0.0
    """v1.2: uniform +- perturbation of the initial leg joint positions."""
    default_episodes: int = 1
    """Seeds per scenario when the caller does not say (v1.2: 3)."""
    default_vx_max: float = LEGACY_VX_MAX
    """Fallback full-stick vx_max (v1.2.1: 5.0; older suites: 3.0)."""
    dash_ref_speed: float = LEGACY_DASH_REF_SPEED
    """Average 100 m speed that earns the full dash speed term (v1.2.1: 5.0)."""
    v12_rules: bool = False
    """Benchmark (v1.2-family) evaluation: MRS phase, point metrics, step logs, selection."""
    wheel_no_load_from_deploy: bool = False
    """v1.2.2: the wheel motor curve keeps the deploy no-load speed (45 rad/s, the
    zero-torque intercept). The hardware wheel speed (40 rad/s, the speed the wheel
    really reaches) caps only the wheel velocity targets and the overspeed check.
    Older suites put the 40 rad/s cap into the motor curve, which leaves too little
    torque near top speed (free spin 35.9 instead of 40 rad/s)."""
    plant: str = "legacy"
    """v1.2.3: ``"p50"`` clips torque with the measured robot (envsuite.plant): the P50 leg
    curve and a 14 N.m / 34 rad/s wheel whose no-load speed is absolute. The policy's
    deploy.yaml actuator block (40 / 80 N.m legs, 45 rad/s wheel placeholder) is then not
    the motor. ``"legacy"`` (every older suite) keeps the linear DC law of that block."""

    def command_limits(self) -> CommandLimits:
        """The suite-default full-stick limits."""
        return CommandLimits(vx_max=self.default_vx_max)

    @property
    def manifest_path(self) -> Path:
        return Path(__file__).resolve().parent / self.manifest_file

    def physics_dict(self) -> dict:
        """The profile rules that enter the frozen manifest."""
        return {
            "hw_torque_nm": list(self.hw_torque_nm) if self.hw_torque_nm else None,
            "hw_velocity_rads": list(self.hw_velocity_rads) if self.hw_velocity_rads else None,
            "joint_order_per_leg": ["hip", "thigh", "calf", "wheel"],
            "friction_priority": self.friction_priority,
            "policy_hz": self.require_policy_hz,
            "history_init_default": self.history_init_default,
            "leg_collision_penalty": self.leg_collision_penalty,
            **({"tilt_inclusive": True} if self.tilt_inclusive else {}),
            **({"sensor_noise": dict(self.sensor_noise)} if self.sensor_noise else {}),
            **({"init_jitter_rad": self.init_jitter_rad} if self.init_jitter_rad else {}),
            **({"default_episodes": self.default_episodes} if self.default_episodes != 1 else {}),
            **({"default_vx_max": self.default_vx_max} if self.default_vx_max != LEGACY_VX_MAX else {}),
            **({"dash_ref_speed": self.dash_ref_speed}
               if self.dash_ref_speed != LEGACY_DASH_REF_SPEED else {}),
            **({"wheel_no_load_from_deploy": True} if self.wheel_no_load_from_deploy else {}),
            **({"plant": self.plant} if self.plant != "legacy" else {}),
        }


PROFILES = {
    "v1": SuiteProfile("v1", suite_env_ids("v1"), "manifest_v1.json", hw_limits=False,
                       hw_torque_nm=None, hw_velocity_rads=None, friction_priority=1,
                       require_policy_hz=None, history_init_default="deploy",
                       leg_collision_penalty=False),
    "v1.1": SuiteProfile("v1.1", suite_env_ids("v1.1"), "manifest_v1_1.json", hw_limits=True,
                         hw_torque_nm=HW_TORQUE_NM, hw_velocity_rads=HW_VELOCITY_RADS,
                         friction_priority=2, require_policy_hz=POLICY_HZ,
                         history_init_default="current", leg_collision_penalty=True),
}
SENSOR_NOISE = (("ang_vel", 0.02), ("proj_grav", 0.01), ("joint_pos", 0.003), ("joint_vel", 0.05))
PROFILES["v1.2"] = SuiteProfile(
    "v1.2", suite_env_ids("v1.2"), "manifest_v1_2.json", hw_limits=True,
    hw_torque_nm=HW_TORQUE_NM, hw_velocity_rads=HW_VELOCITY_RADS, friction_priority=2,
    require_policy_hz=POLICY_HZ, history_init_default="current", leg_collision_penalty=True,
    tilt_inclusive=True, sensor_noise=SENSOR_NOISE, init_jitter_rad=0.02, default_episodes=3,
    v12_rules=True)
PROFILES["v1.2.1"] = SuiteProfile(
    "v1.2.1", suite_env_ids("v1.2.1"), "manifest_v1_2_1.json", hw_limits=True,
    hw_torque_nm=HW_TORQUE_NM, hw_velocity_rads=HW_VELOCITY_RADS, friction_priority=2,
    require_policy_hz=POLICY_HZ, history_init_default="standing", leg_collision_penalty=True,
    tilt_inclusive=True, sensor_noise=SENSOR_NOISE, init_jitter_rad=0.02, default_episodes=3,
    default_vx_max=DEFAULT_VX_MAX, dash_ref_speed=DASH_REF_SPEED, v12_rules=True)
PROFILES["v1.2.2"] = replace(
    PROFILES["v1.2.1"], version="v1.2.2", env_ids=suite_env_ids("v1.2.2"),
    manifest_file="manifest_v1_2_2.json", wheel_no_load_from_deploy=True)
PROFILES["v1.2.3"] = replace(
    PROFILES["v1.2.2"], version="v1.2.3", env_ids=suite_env_ids("v1.2.3"),
    manifest_file="manifest_v1_2_3.json", plant="p50")


def get_profile(suite: str | None = None) -> SuiteProfile:
    return PROFILES[normalise_suite(suite)]


def per_joint(values) -> np.ndarray:
    """Expand per-leg (hip, thigh, calf, wheel) values to the 16 joints."""
    return np.array(list(values) * 4, dtype=np.float64)


# ----------------------------------------------------------------------
@dataclass(frozen=True)
class CommandLimits:
    """Full-stick command magnitudes: an RC fraction 1.0 maps to these."""

    vx_max: float = DEFAULT_VX_MAX
    """Default: the latest suite's (5.0); older suites use ``profile.command_limits()``."""
    vy_max: float = DEFAULT_VY_MAX
    wz_max: float = DEFAULT_WZ_MAX
    source: str = "suite default"

    def scale(self) -> np.ndarray:
        return np.array([self.vx_max, self.vy_max, self.wz_max], dtype=np.float64)

    def to_dict(self) -> dict:
        return asdict(self)


_KEYS = {"vx_max": ("vx_max", "lin_vel_x_max", "max_vx"),
         "vy_max": ("vy_max", "lin_vel_y_max", "max_vy"),
         "wz_max": ("wz_max", "yaw_max", "ang_vel_z_max", "max_wz", "yaw_rate_max")}


def _pick(d: dict[str, Any] | None) -> dict[str, float]:
    """Find vx_max / vy_max / wz_max at the top level or under rc / command_limits / commands."""
    out: dict[str, float] = {}
    if not isinstance(d, dict):
        return out
    blocks = [d] + [d[k] for k in ("rc", "command_limits", "commands", "teleop") if isinstance(d.get(k), dict)]
    for name, aliases in _KEYS.items():
        for b in blocks:
            for a in aliases:
                if b.get(a) is not None:
                    out.setdefault(name, abs(float(b[a])))
    return out


def resolve_command_limits(deploy: dict | None = None, config: dict | None = None,
                           overrides: dict | None = None, deploy_source: str = "deploy.yaml",
                           config_source: str = "config.yaml",
                           profile: SuiteProfile | None = None) -> CommandLimits:
    """Per key: explicit override > policy deploy.yaml > config.yaml > suite default
    (``profile.default_vx_max``; without a profile the latest suite's)."""
    vals = {"vx_max": profile.default_vx_max if profile is not None else DEFAULT_VX_MAX, "vy_max": DEFAULT_VY_MAX, "wz_max": DEFAULT_WZ_MAX}
    src = {k: "suite default" for k in vals}
    for layer, name in ((_pick(config), config_source), (_pick(deploy), deploy_source),
                        ({k: abs(float(v)) for k, v in (overrides or {}).items() if v is not None}, "explicit")):
        for k, v in layer.items():
            if k in vals:
                if not (np.isfinite(v) and v > 0):
                    raise ValueError(f"{k} must be a positive number, got {v!r} ({name})")
                vals[k], src[k] = v, name
    uniq = sorted(set(src.values()))
    source = uniq[0] if len(uniq) == 1 else ", ".join(f"{k}: {src[k]}" for k in vals)
    return CommandLimits(source=source, **vals)


def history_init_choice(value: str | None, profile: SuiteProfile) -> str:
    v = (value or profile.history_init_default).lower()
    if v not in HISTORY_INIT_CHOICES:
        raise ValueError(f"history_init must be one of {HISTORY_INIT_CHOICES}, got {value!r}")
    return v
