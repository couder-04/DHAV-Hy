"""Convert evaluator frames into optional Stage 1 physics channels."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import ArrayLike

from deep.s1.frame_layout import (
    COMMAND_COLUMNS,
    FRAME_SIZE,
    FRAME_SLICES,
    JOINT_SPEED_SCALE,
    KNEE_JOINTS,
    WHEEL_JOINTS,
)

PHYSICS_CHANNEL_COUNT = 14


@dataclass(frozen=True)
class PhysicsCalibration:
    """Store the knee PD, wheel speed loop, and motor parameters.

    The knee proportional gain is in N m/rad and both derivative
    gains are in N m/(rad/s). The action scales convert each unit of
    policy output to knee angle (rad) or wheel speed (rad/s).
    """

    knee_kp: float = 40.0
    knee_kd: float = 1.0
    knee_action_scale: float = 0.25
    wheel_kd: float = 0.5
    wheel_action_scale: float = 5.0
    wheel_radius_m: float = 0.086
    wheel_stall_torque_nm: float = 14.0
    wheel_no_load_speed_rad_s: float = 45.0

    _SAVED_NAMES: ClassVar[dict[str, str]] = {
        "knee_kp": "kp_calf",
        "knee_kd": "kd_calf",
        "knee_action_scale": "scale_calf",
        "wheel_kd": "kd_wheel",
        "wheel_action_scale": "scale_wheel",
        "wheel_radius_m": "r_wheel",
        "wheel_stall_torque_nm": "wheel_stall",
        "wheel_no_load_speed_rad_s": "wheel_noload",
    }

    def to_dict(self) -> dict[str, float]:
        """Write the field names used in collect sidecars and packs."""
        return {saved: getattr(self, name) for name, saved in self._SAVED_NAMES.items()}

    @classmethod
    def from_dict(cls, values: Mapping[str, float]) -> "PhysicsCalibration":
        """Read saved keys or field names, defaulting missing calibration values."""
        defaults = cls().to_dict()
        return cls(
            **{
                name: values.get(saved_name, values.get(name, defaults[saved_name]))
                for name, saved_name in cls._SAVED_NAMES.items()
            }
        )


DEFAULT_PHYSICS_CALIBRATION = PhysicsCalibration()


def roll_from_gravity_rad(gravity: ArrayLike) -> np.ndarray | np.float64:
    """Return float64 roll in radians from body-frame gravity of shape (..., 3).

    At level, gravity points along (0, 0, -1). The atan2 ratio
    cancels the pitch-dependent scale shared by the last two axes.
    """
    gravity_body_frame = np.asarray(gravity, dtype=np.float64)
    return np.arctan2(gravity_body_frame[..., 1], -gravity_body_frame[..., 2])


def physics_channels(
    frames: np.ndarray, calibration: PhysicsCalibration = DEFAULT_PHYSICS_CALIBRATION
) -> np.ndarray:
    """Derive physics channels from evaluator frames (tick_count, 60).

    Returns
    -------
    np.ndarray
        float64 channels (tick_count, 14) in order: four knee torques (N m),
        four wheel drive forces (N), four rim speeds (m/s), pitch and
        roll (rad).
    """
    joint_positions_rad = frames[:, FRAME_SLICES["joint_positions"]]
    joint_speeds_rad_s = frames[:, FRAME_SLICES["joint_speeds"]] / JOINT_SPEED_SCALE
    last_action = frames[:, FRAME_SLICES["last_action"]]
    knee_torque_nm = (
        calibration.knee_kp
        * (
            calibration.knee_action_scale * last_action[:, KNEE_JOINTS]
            - joint_positions_rad[:, KNEE_JOINTS]
        )
        - calibration.knee_kd * joint_speeds_rad_s[:, KNEE_JOINTS]
    )

    wheel_speed_rad_s = joint_speeds_rad_s[:, WHEEL_JOINTS]
    requested_torque_nm = calibration.wheel_kd * (
        calibration.wheel_action_scale * last_action[:, WHEEL_JOINTS] - wheel_speed_rad_s
    )
    is_motoring = requested_torque_nm * wheel_speed_rad_s > 0
    torque_fraction = np.clip(
        1 - np.abs(wheel_speed_rad_s) / calibration.wheel_no_load_speed_rad_s, 0, 1
    )
    torque_limit_nm = np.where(
        is_motoring,
        calibration.wheel_stall_torque_nm * torque_fraction,
        calibration.wheel_stall_torque_nm,
    )
    wheel_drive_force_n = (
        np.clip(requested_torque_nm, -torque_limit_nm, torque_limit_nm) / calibration.wheel_radius_m
    )
    rim_speed_m_s = wheel_speed_rad_s * calibration.wheel_radius_m
    gravity_body_frame = frames[:, FRAME_SLICES["gravity_body_frame"]]
    pitch_rad = -np.arcsin(np.clip(gravity_body_frame[:, 0], -1, 1))
    roll_rad = np.asarray(roll_from_gravity_rad(gravity_body_frame))
    return np.concatenate(
        [knee_torque_nm, wheel_drive_force_n, rim_speed_m_s, pitch_rad[:, None], roll_rad[:, None]],
        axis=1,
    )


def frame_channels(
    frames: ArrayLike,
    *,
    include_commands: bool = True,
    include_physics: bool = False,
    calibration: PhysicsCalibration = DEFAULT_PHYSICS_CALIBRATION,
) -> np.ndarray:
    """Map evaluator frames (tick_count, 60) to float64 history channels.

    Optionally drop command and pose-command columns or append physics
    channels. The output axes are (tick_count, channel_count).
    """
    frames = np.asarray(frames, dtype=np.float64).reshape(-1, FRAME_SIZE)
    channels = frames if include_commands else np.delete(frames, COMMAND_COLUMNS, axis=1)
    if include_physics:
        channels = np.concatenate([channels, physics_channels(frames, calibration)], axis=1)
    return channels


def channel_count(*, include_commands: bool, include_physics: bool) -> int:
    """Return the channel width for the requested frame options."""
    base_count = FRAME_SIZE if include_commands else FRAME_SIZE - len(COMMAND_COLUMNS)
    return base_count + (PHYSICS_CHANNEL_COUNT if include_physics else 0)
