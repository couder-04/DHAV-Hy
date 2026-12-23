"""Read saved driver calibration for Stage 2 frame equations."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from deep.s0.physics import KNEE_EFFORT_NM, WHEEL_COUNT
from deep.s1.physics_channels import PhysicsCalibration

# Collection sidecars may omit the hip and thigh actuator overrides.
LEG_DEFAULTS = {
    "scale_hip": 0.125,
    "scale_thigh": 0.25,
    "effort_hip": 40.0,
    "effort_thigh": 40.0,
    "effort_calf": KNEE_EFFORT_NM,
}

type SavedCalibration = Mapping[str, float] | PhysicsCalibration | None
type CalibrationInput = (
    FeatureCalibration | SavedCalibration | list[SavedCalibration] | tuple[SavedCalibration, ...]
)


@dataclass(frozen=True)
class FeatureCalibration:
    """Float64 leg and wheel constants for one driver or a batch of drivers.

    Gains, action scales and torque limits are in PD controller units.
    The leg arrays have shape (12,) or (episode_count, 12). Wheel
    constants are scalars or arrays of shape (episode_count,).
    """

    leg_kp: np.ndarray
    leg_kd: np.ndarray
    leg_action_scale_rad: np.ndarray
    leg_effort_nm: np.ndarray
    wheel_kd: np.float64 | np.ndarray
    wheel_action_scale_rad_s: np.float64 | np.ndarray
    wheel_radius_m: np.float64 | np.ndarray
    wheel_stall_torque_nm: np.float64 | np.ndarray
    wheel_no_load_speed_rad_s: np.float64 | np.ndarray

    @classmethod
    def from_saved(cls, calibration: CalibrationInput = None) -> "FeatureCalibration":
        """Read sidecar or pack calibration with optional leg overrides."""
        if isinstance(calibration, FeatureCalibration):
            return calibration
        if isinstance(calibration, (list, tuple)):
            members = [cls.from_saved(member) for member in calibration]
            return cls(
                **{
                    name: np.stack([getattr(member, name) for member in members])
                    for name in vars(members[0])
                }
            )
        saved = (
            calibration.to_dict() if isinstance(calibration, PhysicsCalibration) else calibration
        )
        values = {**LEG_DEFAULTS, **(saved or {})}
        # The merge uses only keys that the original sidecars supply.
        physics = PhysicsCalibration.from_dict(
            {key: values[key] for key in PhysicsCalibration().to_dict() if key in values}
        )
        return cls(
            leg_kp=_leg_constants(
                [values.get(f"kp_{part}", physics.knee_kp) for part in ("hip", "thigh", "calf")]
            ),
            leg_kd=_leg_constants(
                [values.get(f"kd_{part}", physics.knee_kd) for part in ("hip", "thigh", "calf")]
            ),
            leg_action_scale_rad=_leg_constants(
                [values["scale_hip"], values["scale_thigh"], physics.knee_action_scale]
            ),
            leg_effort_nm=_leg_constants(
                [values[f"effort_{part}"] for part in ("hip", "thigh", "calf")]
            ),
            wheel_kd=np.float64(physics.wheel_kd),
            wheel_action_scale_rad_s=np.float64(physics.wheel_action_scale),
            wheel_radius_m=np.float64(physics.wheel_radius_m),
            wheel_stall_torque_nm=np.float64(physics.wheel_stall_torque_nm),
            wheel_no_load_speed_rad_s=np.float64(physics.wheel_no_load_speed_rad_s),
        )


def _leg_constants(per_joint: Sequence[float]) -> np.ndarray:
    """Tile one value per leg joint (hip, thigh, calf) over the four legs, shape (12,)."""
    constants = np.empty(3 * WHEEL_COUNT, dtype=np.float64)
    for joint_index, value in enumerate(per_joint):
        constants[joint_index::3] = value
    return constants
