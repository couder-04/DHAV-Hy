"""Prepare calibrated per-frame, evidence, and event channels."""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import ArrayLike

from deep.s0.physics import GRAVITY_M_S2, ROBOT_MASS_KG, WHEEL_COUNT
from deep.s1.frame_layout import (
    BODY_RATE_SCALE,
    FRAME_SLICES,
    JOINT_SPEED_SCALE,
    KNEE_JOINTS,
    WHEEL_JOINTS,
)
from deep.s2.features.array_backend import ArrayBackend, FeatureArray
from deep.s2.features.backends import NumpyBackend
from deep.s2.features.calibration import FeatureCalibration
from deep.s2.features.config import FeatureConfig

LEG_JOINT_INDICES = [index for index in range(16) if index % 4 != 3]
SATURATION_RATIO_LIMIT = 5.0
MINIMUM_TORQUE_CAP_NM = 1e-6
NOMINAL_WHEEL_LOAD_N = ROBOT_MASS_KG * GRAVITY_M_S2 / WHEEL_COUNT


def hold_last(frames: ArrayLike) -> np.ndarray:
    """Return float64 (..., tick_count, 60) frames with finite readings.

    Use the last finite reading in each channel, or zero before the
    first reading of that channel.
    """
    backend = NumpyBackend()
    return cast(np.ndarray, hold_last_array(backend.as_float_array(frames), backend))


def hold_last_array(frames: FeatureArray, backend: ArrayBackend) -> FeatureArray:
    """Forward-fill nonfinite entries using the input array's dtype and device."""
    is_finite = backend.is_finite(frames)
    # The all-finite shortcut is NumPy only: on a GPU tensor `.all()` would force a host sync.
    if isinstance(backend, NumpyBackend) and is_finite.all():
        return frames
    # Put time last so each gather can use a different tick per channel.
    is_finite = is_finite.swapaxes(-1, -2)
    indices = backend.where(is_finite, backend.integer_range(frames.shape[-2], frames), -1)
    last_indices = backend.cumulative_max(indices, -1)
    previous = backend.gather_last(frames.swapaxes(-1, -2), backend.maximum(last_indices, 0))
    return backend.where(last_indices >= 0, previous, 0.0).swapaxes(-1, -2)


@dataclass(frozen=True)
class FrameParts:
    """Derived arrays with the frame's leading axes and backend dtype.

    Physics has 26 columns. Joint speeds (rad/s) and actions each have
    16. Store readings, 0/1 gates, event magnitudes and Boolean event
    states have one value per frame.
    """

    frames: FeatureArray
    physics: FeatureArray
    joint_speeds_rad_s: FeatureArray
    last_actions: FeatureArray
    store_gates: dict[str, FeatureArray]
    store_readings: dict[str, FeatureArray]
    event_magnitudes: dict[str, FeatureArray]
    event_states: dict[str, FeatureArray]


@dataclass(frozen=True)
class _WheelValues:
    speed_rad_s: FeatureArray
    requested_torque_nm: FeatureArray
    cap_nm: FeatureArray
    torque_nm: FeatureArray
    force_n: FeatureArray
    rim_speed_m_s: FeatureArray
    no_load_speed_rad_s: FeatureArray


class FramePhysics:
    """Evaluate shared frame equations with one backend and calibration."""

    def __init__(
        self, config: FeatureConfig, calibration: FeatureCalibration, backend: ArrayBackend
    ) -> None:
        self.config = config
        self.calibration = calibration
        self.backend = backend

    def _constant(
        self, name: str, frames: FeatureArray, time_axes: int, *, is_joint: bool
    ) -> FeatureArray:
        values = self.backend.constant_like(getattr(self.calibration, name), frames)
        if values.ndim == (2 if is_joint else 1):
            channel_shape = (values.shape[1],) if is_joint else (1,)
            values = values.reshape((values.shape[0],) + (1,) * time_axes + channel_shape)
        return values

    def _leg_torques_nm(
        self, frames: FeatureArray, speeds_rad_s: FeatureArray, time_axes: int
    ) -> FeatureArray:
        positions_rad = frames[..., FRAME_SLICES["joint_positions"]][..., LEG_JOINT_INDICES]
        actions = frames[..., FRAME_SLICES["last_action"]][..., LEG_JOINT_INDICES]
        kp, kd, scale_rad, effort_nm = (
            self._constant(name, frames, time_axes, is_joint=True)
            for name in ("leg_kp", "leg_kd", "leg_action_scale_rad", "leg_effort_nm")
        )
        torques_nm = (
            kp * (scale_rad * actions - positions_rad) - kd * speeds_rad_s[..., LEG_JOINT_INDICES]
        )
        if self.config.clip_legs:
            torques_nm = self.backend.clip(torques_nm, -effort_nm, effort_nm)
        return torques_nm

    def _wheels(
        self, frames: FeatureArray, speeds_rad_s: FeatureArray, time_axes: int
    ) -> _WheelValues:
        backend = self.backend
        kd, scale_rad_s, radius_m, stall_nm, no_load_speed_rad_s = (
            self._constant(name, frames, time_axes, is_joint=False)
            for name in (
                "wheel_kd",
                "wheel_action_scale_rad_s",
                "wheel_radius_m",
                "wheel_stall_torque_nm",
                "wheel_no_load_speed_rad_s",
            )
        )
        speed_rad_s = speeds_rad_s[..., WHEEL_JOINTS]
        actions = frames[..., FRAME_SLICES["last_action"]][..., WHEEL_JOINTS]
        requested_torque_nm = kd * (scale_rad_s * actions - speed_rad_s)
        is_motoring = requested_torque_nm * speed_rad_s > 0
        cap_nm = backend.where(
            is_motoring,
            stall_nm
            * backend.clip(1 - backend.absolute(speed_rad_s) / no_load_speed_rad_s, 0.0, 1.0),
            stall_nm + 0 * speed_rad_s,
        )
        torque_nm = backend.clip(requested_torque_nm, -cap_nm, cap_nm)
        return _WheelValues(
            speed_rad_s,
            requested_torque_nm,
            cap_nm,
            torque_nm,
            torque_nm / radius_m,
            speed_rad_s * radius_m,
            no_load_speed_rad_s,
        )

    def frame_parts(self, frames: FeatureArray, *, time_axes: int = 1) -> FrameParts:
        """Compute features of (..., 60) frames without reading other ticks.

        Set time_axes to 1 for (episode_count, tick_count, 60) or 0
        for (episode_count, 60) when using per-episode calibration.
        """
        backend = self.backend
        speeds_rad_s = frames[..., FRAME_SLICES["joint_speeds"]] / JOINT_SPEED_SCALE
        gravity = frames[..., FRAME_SLICES["gravity_body_frame"]]
        leg_torques_nm = self._leg_torques_nm(frames, speeds_rad_s, time_axes)
        wheels = self._wheels(frames, speeds_rad_s, time_axes)
        leading_shape = leg_torques_nm.shape[:-1]
        torques_nm = backend.concatenate(
            [
                leg_torques_nm.reshape(leading_shape + (4, 3)),
                wheels.torque_nm.reshape(leading_shape + (4, 1)),
            ]
        ).reshape(leading_shape + (16,))
        pitch_rad = backend.arctan2(
            -gravity[..., 0], backend.hypotenuse(gravity[..., 1], gravity[..., 2])
        )
        roll_rad = backend.arctan2(gravity[..., 1], -gravity[..., 2])
        physics = backend.concatenate(
            [
                torques_nm,
                wheels.force_n,
                wheels.rim_speed_m_s,
                pitch_rad[..., None],
                roll_rad[..., None],
            ]
        )
        is_slipping, slip_m_s, grip = self._slip(wheels)
        is_saturated, saturation_ratio, motor = self._saturation(wheels)
        has_payload_evidence, payload = self._payload(frames, speeds_rad_s, torques_nm)
        return FrameParts(
            frames,
            physics,
            speeds_rad_s,
            frames[..., FRAME_SLICES["last_action"]],
            {
                "grip": backend.to_float(is_slipping),
                "motor": backend.to_float(is_saturated),
                "payload": backend.to_float(has_payload_evidence),
            },
            {"grip": grip, "motor": motor, "payload": payload},
            {"slip": slip_m_s, "sat": saturation_ratio},
            {"slip": is_slipping, "sat": is_saturated},
        )

    def _slip(self, wheels: _WheelValues) -> tuple[FeatureArray, FeatureArray, FeatureArray]:
        backend = self.backend
        # Rim speed relative to the median is available without a body speed sensor.
        sorted_speeds_m_s = backend.sort_channels(wheels.rim_speed_m_s)
        deviation_m_s = backend.absolute(
            wheels.rim_speed_m_s - 0.5 * (sorted_speeds_m_s[..., 1:2] + sorted_speeds_m_s[..., 2:3])
        )
        is_slipping = deviation_m_s > self.config.slip_thr
        grip = (
            backend.max_channel(backend.where(is_slipping, backend.absolute(wheels.force_n), 0.0))
            / NOMINAL_WHEEL_LOAD_N
        )
        return is_slipping.any(-1), backend.max_channel(deviation_m_s), grip

    def _saturation(self, wheels: _WheelValues) -> tuple[FeatureArray, FeatureArray, FeatureArray]:
        backend = self.backend
        is_saturated = backend.absolute(wheels.requested_torque_nm) > wheels.cap_nm
        ratio = backend.clip(
            backend.absolute(wheels.requested_torque_nm)
            / backend.maximum(wheels.cap_nm, MINIMUM_TORQUE_CAP_NM),
            0.0,
            SATURATION_RATIO_LIMIT,
        )
        motor = backend.max_channel(
            backend.where(
                is_saturated, backend.absolute(wheels.speed_rad_s) / wheels.no_load_speed_rad_s, 0.0
            )
        )
        return is_saturated.any(-1), backend.max_channel(ratio), motor

    def _payload(
        self, frames: FeatureArray, speeds_rad_s: FeatureArray, torques_nm: FeatureArray
    ) -> tuple[FeatureArray, FeatureArray]:
        backend = self.backend
        gyro_rad_s = frames[..., FRAME_SLICES["body_rate"]] / BODY_RATE_SCALE
        gravity = frames[..., FRAME_SLICES["gravity_body_frame"]]
        is_quiet = (
            backend.square_root((gyro_rad_s * gyro_rad_s).sum(-1)) < self.config.quiet_gyro
        ) & (
            backend.max_channel(backend.absolute(speeds_rad_s[..., LEG_JOINT_INDICES]))
            < self.config.quiet_qd
        )
        knee_load_nm = backend.absolute(torques_nm[..., KNEE_JOINTS]).sum(-1)
        return (
            is_quiet & (knee_load_nm > self.config.knee_min),
            knee_load_nm / backend.maximum(-gravity[..., 2], 0.5),
        )
