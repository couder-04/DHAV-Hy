"""Apply the organisers' measured torque-speed limits to the leg joints."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from deep.data.collection.damping_shim import DriverShim
from deep.s0.physics import bus_sag_factor
from deep.s1.frame_layout import KNEE_JOINTS

LEG_PLATEAU_NM = 38.71
HIP_THIGH_INDICES = [0, 1, 4, 5, 8, 9, 12, 13]
KNEE_INDICES = list(KNEE_JOINTS)
LEG_INDICES = HIP_THIGH_INDICES + KNEE_INDICES

# Version of each actuator model's limit rule, saved with every episode so data made under different
# rules is never mixed silently. Bump a version whenever its rule changes.
ACTUATOR_MODEL_VERSIONS = {"sim": 1, "measured": 1, "measured_mirrored": 1}
MEASURED_MODELS = ("measured", "measured_mirrored")
LEGACY_ACTUATOR_MODELS = ("sim", "measured")  # saved without a version key (version 1)


class Actuator(Protocol):
    """Expose the evaluator's live torque and no-load speed scales."""

    effort: NDArray[np.floating]
    v_nl: NDArray[np.floating]
    limits: Callable[[ArrayLike], tuple[NDArray[np.floating], NDArray[np.floating]]]


class RuntimeActuator(Actuator, Protocol):
    """Expose the saturation scale that is adjusted alongside live effort."""

    sat: NDArray[np.floating]


class ActuatorRuntime(Protocol):
    """Expose the organiser runtime fields used for episode actuator tuning."""

    kp: NDArray[np.floating]
    kd: NDArray[np.floating]
    actuator: RuntimeActuator
    policy: object
    policy_dt: float
    raw_action_clip: float | None
    per_joint_kind: list[str]
    action_to_joint: NDArray[np.integer]
    per_joint_scale: NDArray[np.floating]


@dataclass(frozen=True)
class ActuatorBaseline:
    """Unscaled effort (N m) and no-load speed (rad/s), shaped (16,) in policy order."""

    effort_nm: NDArray[np.floating]
    no_load_speed_rad_s: NDArray[np.floating]


def leg_curve(speed_rad_s: ArrayLike) -> NDArray[np.float64]:
    """Return float64 hip/thigh motoring torque in N m with the input shape.

    Speeds are nonnegative in rad/s. The limit falls to zero at about
    24.33 rad/s.
    """
    speed_rad_s = np.asarray(speed_rad_s, dtype=np.float64)
    return np.clip(
        np.minimum(
            LEG_PLATEAU_NM, 53.34 - 0.9759 * speed_rad_s - 0.04997 * speed_rad_s * speed_rad_s
        ),
        0.0,
        None,
    )


def measured_limits(
    joint_speed_rad_s: ArrayLike,
    torque_scale: NDArray[np.floating],
    speed_scale: NDArray[np.floating],
    *,
    is_braking_mirrored: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return lower and upper float64 torque limits (N m) in policy order.

    All inputs and outputs have shape (16,). Only the 12 leg entries in
    each output are defined. Scales are dimensionless. Braking (torque
    against the joint speed) uses the flat plateau by default; with
    ``is_braking_mirrored`` it uses the same curve at ``abs(speed)``, as the
    organisers specified on 28 Nov (task 8).
    """
    joint_speed_rad_s = np.asarray(joint_speed_rad_s, dtype=np.float64)
    lower_nm, upper_nm = np.empty(16), np.empty(16)
    for indices, torque_multiplier, speed_multiplier in (
        (HIP_THIGH_INDICES, 1.0, 1.0),
        (KNEE_INDICES, 2.0, 0.5),
    ):
        curve_speed_rad_s = joint_speed_rad_s[indices] / (speed_multiplier * speed_scale[indices])
        plateau_nm = torque_multiplier * torque_scale[indices] * LEG_PLATEAU_NM
        forward_nm = (
            torque_multiplier
            * torque_scale[indices]
            * leg_curve(np.maximum(curve_speed_rad_s, 0.0))
        )
        reverse_nm = (
            torque_multiplier
            * torque_scale[indices]
            * leg_curve(np.maximum(-curve_speed_rad_s, 0.0))
        )
        braking_upper_nm = reverse_nm if is_braking_mirrored else plateau_nm
        braking_lower_nm = forward_nm if is_braking_mirrored else plateau_nm
        upper_nm[indices] = np.where(curve_speed_rad_s >= 0, forward_nm, braking_upper_nm)
        lower_nm[indices] = np.where(curve_speed_rad_s <= 0, -reverse_nm, -braking_lower_nm)
    return lower_nm, upper_nm


def install_measured_legs(
    actuator: Actuator, baseline: ActuatorBaseline, *, is_braking_mirrored: bool = False
) -> None:
    """Wrap one actuator instance, preserving the original wheel limits.

    Read the live effort and no-load speed on each call so battery sag
    continues to affect the measured limits.
    """
    original_limits = actuator.limits

    # The parameter keeps the evaluator's keyword name `dq`: callers may pass `limits(dq=...)`.
    def limits(dq: ArrayLike) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        joint_speed_rad_s = dq
        lower_nm, upper_nm = original_limits(joint_speed_rad_s)
        torque_scale = np.ones(16)
        torque_scale[LEG_INDICES] = actuator.effort[LEG_INDICES] / baseline.effort_nm[LEG_INDICES]
        speed_scale = np.ones(16)
        speed_scale[LEG_INDICES] = (
            actuator.v_nl[LEG_INDICES] / baseline.no_load_speed_rad_s[LEG_INDICES]
        )
        leg_lower_nm, leg_upper_nm = measured_limits(
            joint_speed_rad_s,
            torque_scale,
            speed_scale,
            is_braking_mirrored=is_braking_mirrored,
        )
        lower_nm[LEG_INDICES], upper_nm[LEG_INDICES] = (
            leg_lower_nm[LEG_INDICES],
            leg_upper_nm[LEG_INDICES],
        )
        return lower_nm, upper_nm

    actuator.limits = limits


class EpisodeActuator:
    """Apply episode gains and voltage changes and restore the reused driver runtime."""

    def __init__(
        self, runtime: ActuatorRuntime, policy: object, world_parameters: Mapping[str, float]
    ) -> None:
        self.runtime = runtime
        self.policy = policy
        self.world_parameters = world_parameters
        self.proportional_gain = runtime.kp.copy()
        self.derivative_gain = runtime.kd.copy()
        self.baseline = ActuatorBaseline(
            runtime.actuator.effort.copy(), runtime.actuator.v_nl.copy()
        )
        self.saturation_nm = runtime.actuator.sat.copy()
        self.policy_period_s = runtime.policy_dt
        self.sag = 1.0
        self.motor_change_factor = 1.0
        self._last_sag_factor = 1.0
        self.driver_shim: DriverShim | None = None

    def configure(self, driver_period_s: float, actuator_model: str) -> None:
        """Scale the current driver for the episode and optionally install the measured curve."""
        runtime, world = self.runtime, self.world_parameters
        runtime.kp = self.proportional_gain * world["kp"]
        if world.get("leg_only_kp", 0):
            runtime.kp[3::4] = self.proportional_gain[3::4]
        runtime.kd = self.derivative_gain * world["kd"]
        runtime.actuator.effort = self.baseline.effort_nm * world["kt"]
        runtime.actuator.sat = self.saturation_nm * world["kt"] * world["voltage"]
        runtime.actuator.v_nl = self.baseline.no_load_speed_rad_s * world["voltage"] / world["kt"]
        runtime.policy_dt = driver_period_s * (1 + world["loop_rate"])
        if actuator_model not in ACTUATOR_MODEL_VERSIONS:
            raise ValueError(f"unknown actuator model {actuator_model!r}")
        if actuator_model in MEASURED_MODELS:
            install_measured_legs(
                runtime.actuator,
                self.baseline,
                is_braking_mirrored=actuator_model == "measured_mirrored",
            )

    def install_driver_shim(self, wheel_shim: str) -> None:
        """Run this episode on official gains with the driver's damping emulated (D107).

        Call after ``configure``: the world's kp / kd factors scale the
        official gains as they scale every driver's own gains; limits, sag
        and motor changes are untouched.
        """
        world = self.world_parameters
        self.driver_shim = DriverShim(self.runtime, self.derivative_gain, wheel_shim)
        self.driver_shim.install(kp_factor=world["kp"], kd_factor=world["kd"])

    def set_motor_change(self, factor: float) -> None:
        """Change the torque capability relative to the episode baseline."""
        self.motor_change_factor = factor
        self.runtime.actuator.effort = (
            self.baseline.effort_nm * self.world_parameters["kt"] * factor
        )
        self.set_sag_factor(self._last_sag_factor)

    def restore(self) -> None:
        """Restore parameters and the policy for the next episode on this driver."""
        runtime = self.runtime
        runtime.policy = self.policy
        if self.driver_shim is not None:
            runtime.raw_action_clip = self.driver_shim.raw_action_clip
            self.driver_shim = None
        self.motor_change_factor = 1.0
        runtime.kp, runtime.kd, runtime.policy_dt = (
            self.proportional_gain,
            self.derivative_gain,
            self.policy_period_s,
        )
        actuator = runtime.actuator
        actuator.effort, actuator.sat, actuator.v_nl = (
            self.baseline.effort_nm,
            self.saturation_nm,
            self.baseline.no_load_speed_rad_s,
        )
        actuator.__dict__.pop("limits", None)

    def nominal_limits(
        self,
        speed_rad_s: NDArray[np.float64],
        *,
        kt_factor: float = 1.0,
        voltage_factor: float = 1.0,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """Read the nominal floating-point (16,) lower and upper torque limits in N m."""
        actuator = self.runtime.actuator
        current = actuator.effort, actuator.sat, actuator.v_nl
        actuator.effort, actuator.sat, actuator.v_nl = (
            self.baseline.effort_nm * kt_factor,
            self.saturation_nm * kt_factor * voltage_factor,
            self.baseline.no_load_speed_rad_s * voltage_factor / kt_factor,
        )
        try:
            return actuator.limits(speed_rad_s)
        finally:
            actuator.effort, actuator.sat, actuator.v_nl = current

    def update_sag(self, torque_nm: NDArray[np.float64], speed_rad_s: NDArray[np.float64]) -> None:
        """Apply bus sag for the next tick using float64 (16,) torques and speeds."""
        world = self.world_parameters
        motoring_power_w = float(np.sum(np.maximum(torque_nm * speed_rad_s, 0.0)))
        self.set_sag_factor(bus_sag_factor(motoring_power_w, world["battery_r"], world["voltage"]))

    def set_sag_factor(self, sag_factor: float) -> None:
        """Set the fraction of unloaded bus voltage available to the motors."""
        world = self.world_parameters
        self._last_sag_factor = sag_factor
        self.sag = sag_factor
        self.runtime.actuator.sat = (
            self.saturation_nm
            * world["kt"]
            * world["voltage"]
            * self.sag
            * self.motor_change_factor
        )
        self.runtime.actuator.v_nl = (
            self.baseline.no_load_speed_rad_s * world["voltage"] * self.sag / world["kt"]
        )
