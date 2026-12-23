"""Training collection's driver-side target correction (D107)."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.shim_saturation import ShimSaturation

if TYPE_CHECKING:
    from deep.data.collection.actuators import ActuatorRuntime

OFFICIAL_LEG_KP = 40.0  # D107: official actuator file, legs
OFFICIAL_LEG_KD = 1.0  # D107
OFFICIAL_WHEEL_KD = 0.5  # D107
WHEEL_SHIM_MODES = ("none", "velocity_ratio")


@dataclass(frozen=True)
class ShimGains:
    """Plant and driver gains in joint order, float (16,).

    ``plant_kp`` (N m/rad) and ``plant_kd`` (N m s/rad) are the gains the
    simulator applies this episode; ``driver_kd`` is the damping the
    driver was trained with, scaled by the same world factor.
    """

    plant_kp: NDArray[np.floating]
    plant_kd: NDArray[np.floating]
    driver_kd: NDArray[np.floating]


def leg_target_shift(damping_gap, joint_speed_rad_s, plant_kp):
    """Return the K2 position correction (rad), with NumPy or torch inputs."""
    return damping_gap * joint_speed_rad_s / plant_kp


def shim_targets(
    targets: NDArray,
    joint_speed_rad_s: NDArray,
    gains: ShimGains,
    is_wheel: NDArray[np.bool_],
    wheel_shim: str,
) -> NDArray:
    """Correct position (rad) and velocity (rad/s) targets at one policy tick.

    Legs (PD: tau = kp (q* - q) - kd dq): q* += (kd_plant - kd_driver) dq / kp_plant.
    Wheels (tau = kd (dq* - dq), kp = 0): with ``"velocity_ratio"``,
    dq* = r dq* + (1 - r) dq with r = kd_driver / kd_plant; ``"none"`` leaves
    wheels unchanged (open design question, REPORTS 30 Nov Q1).

    The shim samples dq at the policy tick while the PD uses live dq on
    every physics step, so torques are equal only at constant dq. A target
    clamp or the torque limit also breaks the equality.
    """
    if wheel_shim not in WHEEL_SHIM_MODES:
        raise ValueError(f"unknown wheel_shim {wheel_shim!r}")
    corrected = targets.astype(float, copy=True)
    is_leg = ~is_wheel
    damping_gap = gains.plant_kd[is_leg] - gains.driver_kd[is_leg]
    corrected[is_leg] += leg_target_shift(
        damping_gap, joint_speed_rad_s[is_leg], gains.plant_kp[is_leg]
    )
    if wheel_shim == "velocity_ratio":
        ratio = gains.driver_kd[is_wheel] / gains.plant_kd[is_wheel]
        corrected[is_wheel] = ratio * targets[is_wheel] + (1 - ratio) * joint_speed_rad_s[is_wheel]
    return corrected


class DriverShim:
    """Run a driver on the official gains with its own damping emulated (D107).

    Only the PD gains change: torque limits, battery sag, motor changes and
    the world's gain factors stay exactly as for every other driver.
    """

    def __init__(self, runtime: "ActuatorRuntime", driver_kd: NDArray, wheel_shim: str) -> None:
        if wheel_shim not in WHEEL_SHIM_MODES:
            raise ValueError(f"unknown wheel_shim {wheel_shim!r}")
        self.runtime = runtime
        self.wheel_shim = wheel_shim
        self.driver_kd = np.asarray(driver_kd, dtype=float).copy()
        self.raw_action_clip = runtime.raw_action_clip
        self.is_wheel = np.asarray(runtime.per_joint_kind) == "velocity"
        self.joints = np.asarray(runtime.action_to_joint)
        self.scales = np.asarray(runtime.per_joint_scale)
        if np.any(self.scales[self.joints] == 0):
            raise ValueError("driver shim requires nonzero per-joint action scales")
        self.saturation = ShimSaturation()

    def install(self, *, kp_factor: float = 1.0, kd_factor: float = 1.0) -> None:
        """Set official gains times the world's factors; the raw clip moves into apply."""
        runtime = self.runtime
        runtime.kp = np.where(self.is_wheel, 0.0, OFFICIAL_LEG_KP * kp_factor)
        runtime.kd = np.where(self.is_wheel, OFFICIAL_WHEEL_KD, OFFICIAL_LEG_KD) * kd_factor
        self.gains = ShimGains(runtime.kp.copy(), runtime.kd.copy(), self.driver_kd * kd_factor)
        # The driver's clip applies to its raw action before the shim; the
        # corrected action may leave that range on purpose.
        runtime.raw_action_clip = None

    def apply(
        self,
        action: NDArray,
        joint_speed_rad_s: NDArray,
        *,
        joint_position_rad: NDArray | None = None,
        command_speed_m_s: float = 0.0,
    ) -> NDArray:
        """Return the corrected action (16,) in the driver's action units.

        With ``joint_position_rad`` (16,), also count whether the shifted
        leg command is clipped this tick (``self.saturation``, Q1).
        """
        if self.raw_action_clip is not None:
            action = np.clip(action, -self.raw_action_clip, self.raw_action_clip)
        joint_targets = np.zeros_like(self.driver_kd)
        joint_targets[self.joints] = action * self.scales[self.joints]
        # Leg corrections are additive, so the default joint offsets cancel
        # when the evaluator converts the corrected action back to targets.
        corrected = shim_targets(
            joint_targets, joint_speed_rad_s, self.gains, self.is_wheel, self.wheel_shim
        )
        if joint_position_rad is not None:
            self.saturation.check(
                self.runtime,
                corrected,
                (joint_position_rad, joint_speed_rad_s),
                command_speed_m_s,
            )
        return corrected[self.joints] / self.scales[self.joints]

    def metadata(self) -> dict:
        """Record the shim flag and the plant / driver gains in joint order."""
        return {
            "driver_shim": True,
            "wheel_shim": self.wheel_shim,
            "gain_set": {
                "kp": self.gains.plant_kp.tolist(),
                "kd": self.gains.plant_kd.tolist(),
                "driver_kd": self.gains.driver_kd.tolist(),
            },
        }
