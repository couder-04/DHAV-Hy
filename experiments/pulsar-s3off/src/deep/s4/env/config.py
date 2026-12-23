"""Settings of the S4 robot environment that do not need mjlab (M1.4).

Official actuator (organisers, 14 Nov; Pipeline page s4-st-out): legs tau = kp (q* - q) - kd qdot
with kp 40, kd 1; wheels tau = kd_w (w* - w) with kd_w 0.5; wheel targets clipped to +-45 rad/s;
leg targets q* = q0 + s a with s 0.125 (hip), 0.25 (thigh, calf); wheel targets w* = 5 a.
The robot files are read at run time from `robot_xml_path`; they are never copied here.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from deep.leg_actuators import DEFAULT_LEG_ACTUATOR_LAW, LegActuatorLaw, check_leg_actuator_law
from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.s4.costs.config import FALL_HEIGHT_M

LEG_STIFFNESS_NM_RAD = 40.0  # official kp
LEG_DAMPING_NM_S_RAD = 1.0  # official kd (K1, D86: no damping shim)
WHEEL_DAMPING_NM_S_RAD = 0.5  # official wheel kd
WHEEL_TARGET_CLIP_RAD_S = 45.0  # official +-45 clip
HIP_ACTION_SCALE_RAD = 0.125  # s4-st-out
THIGH_CALF_ACTION_SCALE_RAD = 0.25  # s4-st-out
WHEEL_ACTION_SCALE_RAD_S = 5.0  # s4-st-out
PHYSICS_TIMESTEP_S = 0.0005  # s4-st-out: the PD law runs at 2 kHz
WHEEL_ACTION_BOUND = WHEEL_TARGET_CLIP_RAD_S / WHEEL_ACTION_SCALE_RAD_S  # 9: a = 9 gives 45 rad/s
SELF_CLEARANCE_MARGIN_M = 0.0  # user 1 Dec 2026: MULTICCD on, so no margin (MuJoCo Warp rule)
# The organisers' MJCF <option impratio="100">. mjlab's MjSpec.attach drops the robot's <option>
# and MujocoCfg defaults to 1 (PARAM log, 2 Dec 2026), so it is set explicitly.
OFFICIAL_IMPRATIO = 100.0


WheelSpeedCapModel = Literal["clip", "torque_line"]


@dataclass(frozen=True, kw_only=True)
class WheelSpeedCapConfig:
    """Per-episode wheel speed range and PPO anneal settings.

    Attributes
    ----------
    range_rad_s : tuple[float, float]
        Bounds of the uniform per-robot draw.
    model : WheelSpeedCapModel
        Keep the original torque line with a driving cutoff, or move its no-load speed.
    anneal_fraction : float
        Fraction of fine-tuning updates used to reach the sampled cap.
    start_rad_s : float
        Applied cap at the first fine-tuning update.
    anneal_start_update : int | None
        Original fine-tune update index when resuming an interrupted fine-tune.
    """

    model: WheelSpeedCapModel
    range_rad_s: tuple[float, float] = (33.0, 35.0)
    anneal_fraction: float = 0.3
    start_rad_s: float = WHEEL_TARGET_CLIP_RAD_S
    anneal_start_update: int | None = None

    def __post_init__(self) -> None:
        """Validate the range, model and schedule."""
        lower_rad_s, upper_rad_s = self.range_rad_s
        object.__setattr__(self, "range_rad_s", (lower_rad_s, upper_rad_s))
        if not 0 < lower_rad_s <= upper_rad_s <= self.start_rad_s < float("inf"):
            raise ValueError(
                "wheel speed cap range must be positive, ordered and at most start_rad_s"
            )
        if self.model not in ("clip", "torque_line"):
            raise ValueError("wheel speed cap model must be clip or torque_line")
        if not 0 < self.anneal_fraction <= 1:
            raise ValueError("wheel speed cap anneal_fraction must be in (0, 1]")
        if self.anneal_start_update is not None and self.anneal_start_update < 0:
            raise ValueError("wheel speed cap anneal_start_update must be nonnegative")


@dataclass(frozen=True, kw_only=True)
class S4EnvConfig:
    """Robot, actuator and timing settings of the S4 environment.

    Attributes
    ----------
    robot_xml_path : Path
        The robot MJCF (organisers' files, read in place). Required.
    default_joint_positions_rad : tuple[float, ...]
        q0 per joint in policy order (16, wheels 0). Required: comes with the deploy file.
    integrator : Literal["euler", "implicitfast"]
        mjlab's integrator. D109 Q24: implicitfast (stable with joint damping at the same
        dt); the organisers' MJCF uses RK4, which MuJoCo Warp does not offer, so every
        candidate is checked in their evaluator with RK4.
    self_clearance_margin_m : float
        Geom margin (with an equal gap, so no force) up to which near self-contacts are
        reported, for the minimum self clearance. 0 (user 1 Dec 2026: MULTICCD stays on, as
        mjlab sets it, and MuJoCo Warp refuses a non-zero margin with MULTICCD): only actual
        self contact is seen, so the near-miss floor (Q22) cannot fire in training.
    leg_action_bound : float
        Bound B of the leg actions, a = B tanh(z). D109 Q25: compute it with
        `deep.s4.env.action_bound.leg_action_bound` from the MJCF ranges.
    contact_sensor_max_matches : int | None
        Maximum matches per Warp contact sensor. None keeps the mjlab default.
    is_self_contact_terminal : bool
        Whether a self contact ends the episode.
    fall_height_m : float
        Terrain-relative base height (m) below which the episode ends; must match
        ``CostConfig.fall_height_m`` so C1 and termination stay consistent.
    knee_floor_m : float | None
        When set, end the episode if the lowest calf-link origin clearance above terrain
        (index 0 of ``fk_clearances_m``, m) drops below this floor; implies
        ``terrain_relative_calf_clearance``.
    ipsilateral_floor_m : float | None
        When set, end the episode if the smallest same-side front-to-rear wheel-centre
        distance (index 1 of ``fk_clearances_m``, m) drops below this floor; None keeps
        old behaviour.
    is_leg_floor_terminal : bool
        When True, end the episode if any hip/thigh/calf floor contact force exceeds the
        1 N contact threshold (``CONTACT_FORCE_THRESHOLD_N``).
    has_wheel_guards : bool
        Add a massless sphere of wheel radius to every wheel that collides only with the other
        wheels' spheres. MuJoCo Warp drops in-line wheel-wheel cylinder contacts once they
        overlap by about 2 cm (4 Dec 2026), so without guards the wheels pass through each other
        in training while the CPU evaluator scores them as self contact.
    """

    robot_xml_path: Path
    default_joint_positions_rad: tuple[float, ...]
    integrator: Literal["euler", "implicitfast"] = "implicitfast"  # D109 Q24
    leg_action_bound: float
    self_clearance_margin_m: float = SELF_CLEARANCE_MARGIN_M
    leg_actuator_law: LegActuatorLaw = DEFAULT_LEG_ACTUATOR_LAW
    leg_stiffness_nm_rad: float = LEG_STIFFNESS_NM_RAD
    leg_damping_nm_s_rad: float = LEG_DAMPING_NM_S_RAD
    wheel_damping_nm_s_rad: float = WHEEL_DAMPING_NM_S_RAD
    wheel_target_clip_rad_s: float = WHEEL_TARGET_CLIP_RAD_S
    wheel_speed_cap: WheelSpeedCapConfig | None = None
    physics_timestep_s: float = PHYSICS_TIMESTEP_S
    impratio: float = OFFICIAL_IMPRATIO
    policy_period_s: float = FRAME_PERIOD_S  # 50 Hz
    use_max_leg_ground_force: bool = True
    clip_wheel_targets: bool = True
    # MuJoCo Warp contact / constraint buffers per robot (mjlab nconmax, njmax); None keeps
    # mjlab's heuristic. Too small overflows ("please increase nconmax") and drops contacts.
    contacts_per_robot: int | None = None
    constraints_per_robot: int | None = None
    contact_sensor_max_matches: int | None = None
    is_self_contact_terminal: bool = True
    fall_height_m: float = FALL_HEIGHT_M
    knee_floor_m: float | None = None
    ipsilateral_floor_m: float | None = None
    is_leg_floor_terminal: bool = False
    has_wheel_guards: bool = False
    calf_action_min: float | None = None
    calf_action_max: float | None = None

    def __post_init__(self) -> None:
        """Check the joint count and that the policy period is whole physics steps."""
        check_leg_actuator_law(self.leg_actuator_law)
        if self.leg_actuator_law == "evaluator_dc" and (
            self.leg_stiffness_nm_rad != LEG_STIFFNESS_NM_RAD
            or self.leg_damping_nm_s_rad != LEG_DAMPING_NM_S_RAD
        ):
            raise ValueError("evaluator_dc requires leg stiffness 40 and damping 1")
        if len(self.default_joint_positions_rad) != 16:
            raise ValueError("default_joint_positions_rad needs 16 values in policy order")
        if abs(self.decimation * self.physics_timestep_s - self.policy_period_s) > 1e-9:
            raise ValueError("policy_period_s must be a whole number of physics steps")
        if self.clip_wheel_targets and not 0.0 < self.wheel_target_clip_rad_s < float("inf"):
            raise ValueError("wheel_target_clip_rad_s must be finite and positive")
        max_matches = self.contact_sensor_max_matches
        if max_matches is not None and (type(max_matches) is not int or max_matches < 1):
            raise ValueError("contact_sensor_max_matches must be a positive integer")
        if not math.isfinite(self.fall_height_m) or self.fall_height_m < 0.0:
            raise ValueError("fall_height_m must be finite and nonnegative")
        if self.knee_floor_m is not None and (
            not math.isfinite(self.knee_floor_m) or self.knee_floor_m < 0.0
        ):
            raise ValueError("knee_floor_m must be finite and nonnegative")
        if self.ipsilateral_floor_m is not None and (
            not math.isfinite(self.ipsilateral_floor_m) or self.ipsilateral_floor_m < 0.0
        ):
            raise ValueError("ipsilateral_floor_m must be finite and nonnegative")
        for bname in ("calf_action_min", "calf_action_max"):
            bval = getattr(self, bname)
            if bval is not None and not math.isfinite(bval):
                raise ValueError(f"{bname} must be finite")
        if (
            self.calf_action_min is not None
            and self.calf_action_max is not None
            and self.calf_action_min >= self.calf_action_max
        ):
            raise ValueError("calf_action_min must be strictly less than calf_action_max")

    @property
    def decimation(self) -> int:
        """Physics steps per policy tick (40 at 2 kHz and 50 Hz)."""
        return round(self.policy_period_s / self.physics_timestep_s)
