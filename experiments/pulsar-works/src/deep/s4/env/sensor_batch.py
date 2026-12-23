"""Batched torch implementation of the collector's S1 observation and timing wrapper."""

import math

import torch
from torch import Tensor

from deep.data.collection.sensor_wrapper import WHEEL_INDICES
from deep.s0.parameters import WORLD_PARAMETERS_BY_NAME
from deep.s1.frame_layout import (
    BODY_RATE_SCALE,
    FRAME_SIZE,
    FRAME_SLICES,
    JOINT_SPEED_SCALE,
    KNEE_JOINTS,
)
from deep.s1.physics_channels import PhysicsCalibration
from deep.s4.env.config import WheelSpeedCapModel
from deep.s4.env.state_builder import SimulatorReading, rotate_world_to_body
from deep.s4.worlds.planner import world_column


def _rotation_xy(rx_rad: Tensor, ry_rad: Tensor) -> Tensor:
    """Build float32 (batch, 3, 3) IMU misalignment matrices ``Ry(ry) @ Rx(rx)``."""
    cx, sx = rx_rad.cos(), rx_rad.sin()
    cy, sy = ry_rad.cos(), ry_rad.sin()
    zeros = torch.zeros_like(cx)
    row0 = torch.stack((cy, sy * sx, sy * cx), dim=-1)
    row1 = torch.stack((zeros, cx, -sx), dim=-1)
    row2 = torch.stack((-sy, cy * sx, cy * cx), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


class SensorBatch:
    """Track the collector's sensor errors and delays independently per robot on device."""

    def __init__(  # noqa: PLR0913
        self,
        count: int,
        period_s: float,
        device: str,
        seed: int,
        *,
        always_delay: bool,
        continuous_obs_delay: bool = False,
        imu_tilt_bias_deg: float = 0.0,
    ) -> None:
        if not math.isfinite(imu_tilt_bias_deg) or imu_tilt_bias_deg < 0.0:
            raise ValueError("imu_tilt_bias_deg must be finite and non-negative")
        self.period_s: float | Tensor = period_s
        self.always_delay = always_delay
        self.continuous_obs_delay = continuous_obs_delay
        self.imu_tilt_bias_deg = imu_tilt_bias_deg
        self._imu_tilt_rad = math.radians(imu_tilt_bias_deg)
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.rows = torch.arange(count, device=device)
        self.wheels = torch.zeros(16, dtype=torch.bool, device=device)
        self.wheels[WHEEL_INDICES] = True
        self.frame_history = torch.zeros(count, 4, FRAME_SIZE, device=device)
        self.action_history = torch.zeros(count, 8, 16, device=device)
        self.last_frame = self.frame_history[:, 0].clone()
        self.smoothed = self.action_history[:, 0].clone()
        self.has_frame = torch.zeros(count, dtype=torch.bool, device=device)
        self.has_action = self.has_frame.clone()
        self.gyro_walk = torch.zeros(count, 3, device=device)
        self.gravity = torch.zeros_like(self.gyro_walk)
        self.joint_position = torch.zeros_like(self.smoothed)
        self.gyro_bias = torch.zeros_like(self.gyro_walk)
        self.gravity_bias = torch.zeros_like(self.gyro_walk)
        self.joint_zero = torch.zeros_like(self.smoothed)
        self.imu_tilt_matrix = torch.eye(3, device=device).unsqueeze(0).expand(count, 3, 3).clone()

    def _uniform(self, reference: Tensor, amplitude: float = 1.0) -> Tensor:
        return amplitude * (
            2 * torch.rand(reference.shape, generator=self.generator, device=reference.device) - 1
        )

    def _value(self, name: str) -> Tensor:
        return world_column(self.worlds, name)[:, None]

    def _effective(self, name: str) -> Tensor:
        value = self._value(name)
        if self.always_delay and name in ("cmd_delay_ms", "obs_delay_ms", "jitter_ms"):
            return value
        return torch.where(self.enabled, value, WORLD_PARAMETERS_BY_NAME[name].nominal_value)

    def reset(self, mask: Tensor, worlds: Tensor) -> None:
        """Reset timing and sensor history for the bool (num_envs,) mask."""
        self.worlds = worlds
        self.enabled = self._value("errors_on") > 0.5
        self.has_frame &= ~mask
        self.has_action &= ~mask
        self.gyro_walk.masked_fill_(mask[:, None], 0)
        for buffer, name in (
            (self.gyro_bias, "gyro_bias"),
            (self.gravity_bias, "grav_bias"),
            (self.joint_zero, "joint_zero"),
        ):
            sample = self._uniform(buffer) * self._value(name)
            buffer.copy_(torch.where(mask[:, None], sample, buffer))
        if self.imu_tilt_bias_deg > 0.0:
            tilt_angles = self._uniform(self.gyro_walk[:, :2], self._imu_tilt_rad)
            tilt_rot = _rotation_xy(tilt_angles[:, 0], tilt_angles[:, 1])
            self.imu_tilt_matrix.copy_(
                torch.where(mask[:, None, None], tilt_rot, self.imu_tilt_matrix)
            )

    def _sensor_errors(self, frame: Tensor, torque_nm: Tensor) -> Tensor:
        noisy = frame.clone()
        self.gyro_walk += (
            torch.randn(self.gyro_walk.shape, generator=self.generator, device=frame.device)
            * 0.0005
        )
        body_rate = noisy[:, FRAME_SLICES["body_rate"]]
        gravity = frame[:, FRAME_SLICES["gravity_body_frame"]]
        if self.imu_tilt_bias_deg > 0.0:
            body_rate = torch.bmm(self.imu_tilt_matrix, body_rate.unsqueeze(-1)).squeeze(-1)
            gravity = torch.bmm(self.imu_tilt_matrix, gravity.unsqueeze(-1)).squeeze(-1)
        noisy[:, FRAME_SLICES["body_rate"]] = body_rate + BODY_RATE_SCALE * (
            self.gyro_bias + self.gyro_walk + self._uniform(self.gyro_walk, 0.2)
        )
        gravity = gravity + self.gravity_bias + self._uniform(gravity, 0.05)
        weight = (self.period_s / self._value("grav_lag_s").clamp_min(self.period_s)).clamp_max(1)
        self.gravity = torch.where(
            self.has_frame[:, None], self.gravity + weight * (gravity - self.gravity), gravity
        )
        noisy[:, FRAME_SLICES["gravity_body_frame"]] = self.gravity / (
            torch.linalg.vector_norm(self.gravity, dim=1, keepdim=True) + 1e-9
        )
        joint = frame[:, FRAME_SLICES["joint_positions"]]
        position = joint + self.joint_zero + self._value("flex") * torque_nm
        position += self._uniform(position, 0.01)
        moved = (position - self.joint_position).abs() > self._value("play")
        self.joint_position = torch.where(
            moved | ~self.has_frame[:, None], position, self.joint_position
        )
        quantum = self._value("rounding")
        rounded = (self.joint_position / quantum.clamp_min(1e-9)).round() * quantum
        position = torch.where(quantum > 0, rounded, self.joint_position)
        noisy[:, FRAME_SLICES["joint_positions"]] = torch.where(self.wheels, joint, position)
        noisy[:, FRAME_SLICES["joint_speeds"]] += JOINT_SPEED_SCALE * self._uniform(position, 0.5)
        return torch.where(self.enabled, noisy, frame)

    def frame(self, frame: Tensor, torque_nm: Tensor) -> Tensor:
        """Return delayed float (num_envs, 60) frames, with current command and last action."""
        noisy = self._sensor_errors(frame, torque_nm)
        history = torch.cat((noisy[:, None], self.frame_history[:, :-1]), 1)
        self.frame_history = torch.where(self.has_frame[:, None, None], history, noisy[:, None])
        if self.continuous_obs_delay:
            period = (
                self.period_s.squeeze(-1) if isinstance(self.period_s, Tensor) else self.period_s
            )
            delay_ticks = self._effective("obs_delay_ms")[:, 0] / (1000.0 * period)
            max_index = self.frame_history.shape[1] - 1
            newer = delay_ticks.long().clamp(0, max_index)
            older = (newer + 1).clamp(0, max_index)
            fraction = (delay_ticks - delay_ticks.floor()).clamp(0.0, 1.0)[:, None]
            delayed = torch.lerp(
                self.frame_history[self.rows, newer],
                self.frame_history[self.rows, older],
                fraction,
            )
        else:
            delay = (self._effective("obs_delay_ms") / (1000 * self.period_s)).round().long()[:, 0]
            max_index = self.frame_history.shape[1] - 1
            delayed = self.frame_history[self.rows, delay.clamp_max(max_index)]
        dropped = (self._uniform(self.last_frame[:, :1]) + 1) / 2 < self._effective("drop_p")
        self.last_frame = torch.where(dropped & self.has_frame[:, None], self.last_frame, delayed)
        self.has_frame.fill_(True)
        result = self.last_frame.clone()
        for name in ("command", "last_action"):
            columns = FRAME_SLICES[name]
            result[:, columns] = frame[:, columns]
        return result

    def action(self, actions: Tensor) -> Tensor:
        """Return delayed float (num_envs, 16) action units, including the wheel gain."""
        smoothing = self._effective("smoothing")
        self.smoothed = torch.where(
            self.has_action[:, None], smoothing * self.smoothed + (1 - smoothing) * actions, actions
        )
        gained = self.smoothed * torch.where(self.wheels, self._value("wheel_gain"), 1.0)
        history = torch.cat((gained[:, None], self.action_history[:, :-1]), 1)
        self.action_history = torch.where(self.has_action[:, None, None], history, gained[:, None])
        self.has_action.fill_(True)
        leg_ms = self._effective("cmd_delay_ms")
        jitter_ms = (self._uniform(leg_ms) + 1) / 2 * self._effective("jitter_ms")
        delay = (leg_ms * torch.where(self.wheels, 0.5, 1.0) + jitter_ms) / (1000 * self.period_s)
        newer = delay.long().clamp_max(self.action_history.shape[1] - 1)
        older = (newer + 1).clamp_max(self.action_history.shape[1] - 1)
        fraction = delay - delay.floor()
        return torch.lerp(
            self.action_history.gather(1, newer[:, None]).squeeze(1),
            self.action_history.gather(1, older[:, None]).squeeze(1),
            fraction,
        )

    def clean_frame(
        self,
        reading: SimulatorReading,
        stance_rad: Tensor,
        command: Tensor,
        pose: Tensor,
        last_actions: Tensor,
    ) -> Tensor:
        """Pack evaluator frames from one physical reading, in the shared S1 order."""
        down = torch.zeros_like(reading.base_angular_velocity_world_rad_s)
        down[:, 2] = -1
        positions = reading.joint_positions_rad - stance_rad
        return torch.cat(
            (
                command,
                BODY_RATE_SCALE
                * rotate_world_to_body(
                    reading.base_quaternion_wxyz, reading.base_angular_velocity_world_rad_s
                ),
                rotate_world_to_body(reading.base_quaternion_wxyz, down),
                torch.where(self.wheels, 0.0, positions),
                JOINT_SPEED_SCALE * reading.joint_velocities_rad_s,
                last_actions,
                pose,
            ),
            dim=1,
        )


def belief_channels(  # noqa: PLR0913
    frame: Tensor,
    *,
    include_commands: bool,
    include_physics: bool,
    calibration: PhysicsCalibration,
    wheel_cap_rad_s: Tensor | None = None,
    wheel_cap_model: WheelSpeedCapModel = "clip",
) -> Tensor:
    """Mirror S1 channel selection for float (num_envs, 60) delivered frames."""
    channels = frame if include_commands else frame[:, 3:57]
    if not include_physics:
        return channels
    positions = frame[:, FRAME_SLICES["joint_positions"]]
    speeds = frame[:, FRAME_SLICES["joint_speeds"]] / JOINT_SPEED_SCALE
    action = frame[:, FRAME_SLICES["last_action"]]
    knees = list(KNEE_JOINTS)
    knee_torque = (
        calibration.knee_kp
        * (calibration.knee_action_scale * action[:, knees] - positions[:, knees])
        - calibration.knee_kd * speeds[:, knees]
    )
    wheel_speed = speeds[:, WHEEL_INDICES]
    target_rad_s = calibration.wheel_action_scale * action[:, WHEEL_INDICES]
    no_load_rad_s = calibration.wheel_no_load_speed_rad_s
    if wheel_cap_rad_s is not None:
        target_rad_s = target_rad_s.clamp(-wheel_cap_rad_s, wheel_cap_rad_s)
        if wheel_cap_model == "torque_line":
            no_load_rad_s = wheel_cap_rad_s
    torque = calibration.wheel_kd * (target_rad_s - wheel_speed)
    fraction = (1 - wheel_speed.abs() / no_load_rad_s).clamp(0, 1)
    if wheel_cap_rad_s is not None and wheel_cap_model == "clip":
        fraction.masked_fill_(wheel_speed.abs() >= wheel_cap_rad_s, 0)
    limit = calibration.wheel_stall_torque_nm * torch.where(torque * wheel_speed > 0, fraction, 1)
    drive_force = torque.clamp(-limit, limit) / calibration.wheel_radius_m
    gravity = frame[:, FRAME_SLICES["gravity_body_frame"]]
    return torch.cat(
        (
            channels,
            knee_torque,
            drive_force,
            wheel_speed * calibration.wheel_radius_m,
            -gravity[:, :1].clamp(-1, 1).asin(),
            torch.atan2(gravity[:, 1:2], -gravity[:, 2:3]),
        ),
        dim=1,
    )
