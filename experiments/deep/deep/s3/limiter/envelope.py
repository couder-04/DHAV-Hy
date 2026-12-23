"""The seven caps now (D42) from the careful S2 bounds (D38) and the robot stance (A2, A3)."""

import torch
from torch import Tensor, nn

from deep.s1.frame_layout import FRAME_SLICES
from deep.s3.limiter import caps
from deep.s3.limiter.belief_layout import gauss_column
from deep.s3.limiter.config import LimiterConfig


def body_pitch_abs_rad(gravity_body_frame: Tensor) -> Tensor:
    """Return |pitch| (rad), shape (batch,), from the S1 down-pointing gravity (batch, 3).

    Level stance reads gravity (0, 0, -1); a nose-up or nose-down tilt moves
    part of it onto the body x axis.
    """
    level_part = torch.sqrt(gravity_body_frame[:, 1] ** 2 + gravity_body_frame[:, 2] ** 2)
    return torch.atan2(gravity_body_frame[:, 0].abs(), level_part)


class CapEnvelope(nn.Module):
    """Compute vx_max, vx_min, vy_max, wz_max, a_brake_max, a_accel_max, vw_max per tick.

    Grip uses the lower bound mu - k sigma; braking also takes the ground-ahead
    drop, mu_worst = (1 - Delta) mu_lb (D38). Slope is the upper bound of
    |slope| from S2, or the body pitch from the S1 gravity vector when that is
    larger and ``is_gravity_pitch_used``. Delays (R-b) use upper bounds.
    """

    def __init__(self, config: LimiterConfig) -> None:
        super().__init__()
        self.register_buffer(
            "conformal_k", torch.tensor(config.bounds.conformal_k, dtype=torch.float32)
        )
        self.ground_ahead_drop = float(config.bounds.ground_ahead_drop)
        self.grip_column = gauss_column("grip")
        self.slope_column = gauss_column("slope")
        self.vx_com_column = gauss_column("vx_com")
        self.vy_com_column = gauss_column("vy_com")
        self.command_delay_column = gauss_column("cmd_delay_ms")
        self.observation_delay_column = gauss_column("obs_delay_ms")
        stance = config.stance
        self.height_m = float(stance.height_m)
        self.front_distance_m = float(stance.front_distance_m)
        self.rear_distance_m = float(stance.rear_distance_m)
        self.track_width_m = float(stance.track_width_m)
        self.lean_max_rad = float(config.lean_max_rad)
        self.declared_vx_min_m_s = float(config.declared.vx_min_m_s)
        self.declared_vx_max_m_s = float(config.declared.vx_max_m_s)
        self.declared_vy_max_m_s = float(config.declared.vy_max_m_s)
        self.declared_wz_max_rad_s = float(config.declared.wz_max_rad_s)
        self.has_stop_budget = config.stop_distance_budget_m is not None
        self.stop_distance_budget_m = float(config.stop_distance_budget_m or 0.0)
        self.is_gravity_pitch_used = bool(config.is_gravity_pitch_used)
        self.gravity_start = FRAME_SLICES["gravity_body_frame"].start
        self.gravity_stop = FRAME_SLICES["gravity_body_frame"].stop
        self.careful_grip = float(config.safe_mode.careful_grip)
        self.safe_speed_cap_m_s = float(config.safe_mode.speed_cap_m_s)
        self.push_speed_cap_m_s = float(config.push_hold.speed_cap_m_s)

    def _lower(self, mean: Tensor, sigma: Tensor, column: int) -> Tensor:
        return mean[:, column] - self.conformal_k[column] * sigma[:, column]

    def _abs_upper(self, mean: Tensor, sigma: Tensor, column: int) -> Tensor:
        return mean[:, column].abs() + self.conformal_k[column] * sigma[:, column]

    def _adverse_angle_rad(self, mean: Tensor, sigma: Tensor, frame: Tensor) -> Tensor:
        slope_rad = caps.degrees_to_radians(self._abs_upper(mean, sigma, self.slope_column))
        if self.is_gravity_pitch_used:
            slope_rad = torch.maximum(
                slope_rad, body_pitch_abs_rad(frame[:, self.gravity_start : self.gravity_stop])
            )
        return slope_rad

    def _accelerations(
        self, grip_lb: Tensor, adverse_angle_rad: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        height_m = torch.full_like(grip_lb, self.height_m)
        grip_worst = (1 - self.ground_ahead_drop) * grip_lb
        nosedive_m_s2 = caps.pitch_limit_m_s2(
            torch.full_like(grip_lb, self.front_distance_m), height_m
        )
        front_lift_m_s2 = caps.pitch_limit_m_s2(
            torch.full_like(grip_lb, self.rear_distance_m), height_m
        )
        brake_m_s2 = torch.minimum(
            caps.brake_grip_m_s2(grip_worst, adverse_angle_rad), nosedive_m_s2
        )
        accel_m_s2 = torch.minimum(
            caps.brake_grip_m_s2(grip_lb, adverse_angle_rad), front_lift_m_s2
        )
        rollover_m_s2 = caps.rollover_m_s2(torch.full_like(grip_lb, self.track_width_m), height_m)
        lean_m_s2 = caps.lean_m_s2(torch.full_like(grip_lb, self.lean_max_rad))
        vw_m_s2 = torch.minimum(
            torch.minimum(caps.turn_grip_m_s2(grip_lb), rollover_m_s2), lean_m_s2
        )
        return brake_m_s2.clamp_min(0.0), accel_m_s2.clamp_min(0.0), vw_m_s2.clamp_min(0.0)

    def _translation_cap_m_s(
        self, mean: Tensor, sigma: Tensor, brake_m_s2: Tensor, holds: tuple[Tensor, Tensor]
    ) -> Tensor:
        is_safe_mode, is_push_hold = holds
        cap_m_s = torch.full_like(brake_m_s2, float("inf"))
        if self.has_stop_budget:
            command_delay_ms = mean[:, self.command_delay_column] + (
                self.conformal_k[self.command_delay_column] * sigma[:, self.command_delay_column]
            )
            observation_delay_ms = mean[:, self.observation_delay_column] + (
                self.conformal_k[self.observation_delay_column]
                * sigma[:, self.observation_delay_column]
            )
            delay_s = (command_delay_ms + observation_delay_ms).clamp_min(0.0) / 1000.0
            budget_m = torch.full_like(brake_m_s2, self.stop_distance_budget_m)
            cap_m_s = caps.stop_speed_cap_m_s(budget_m, delay_s, brake_m_s2)
        cap_m_s = torch.where(is_push_hold, cap_m_s.clamp_max(self.push_speed_cap_m_s), cap_m_s)
        return torch.where(is_safe_mode, cap_m_s.clamp_max(self.safe_speed_cap_m_s), cap_m_s)

    def forward(
        self,
        belief: tuple[Tensor, Tensor],
        frame: Tensor,
        previous_command: Tensor,
        holds: tuple[Tensor, Tensor],
    ) -> Tensor:
        """Return the caps now, float tensor (batch, 7) in contract order.

        Parameters
        ----------
        belief : (gauss_mean, gauss_sigma), each (batch, GAUSS_HEAD_COUNT), physical units;
            sigma already widened by the ensemble spread.
        frame : (batch, 60) S1 frame.
        previous_command : (batch, 3) last governed u (m/s, m/s, rad/s).
        holds : (is_safe_mode, is_push_hold), bool (batch,).
        """
        mean, sigma = belief
        grip_lb = self._lower(mean, sigma, self.grip_column).clamp_min(0.0)
        grip_lb = torch.where(holds[0], grip_lb.clamp_max(self.careful_grip), grip_lb)
        adverse_angle_rad = self._adverse_angle_rad(mean, sigma, frame)
        brake_m_s2, accel_m_s2, vw_m_s2 = self._accelerations(grip_lb, adverse_angle_rad)
        translation_m_s = self._translation_cap_m_s(mean, sigma, brake_m_s2, holds)
        vx_max_m_s = translation_m_s.clamp_max(self.declared_vx_max_m_s)
        vx_min_m_s = (-translation_m_s).clamp_min(self.declared_vx_min_m_s)
        vy_max_m_s = translation_m_s.clamp_max(self.declared_vy_max_m_s)
        speed_ub_m_s = torch.hypot(
            self._abs_upper(mean, sigma, self.vx_com_column),
            self._abs_upper(mean, sigma, self.vy_com_column),
        )
        speed_m_s = torch.maximum(speed_ub_m_s, previous_command[:, 0].abs()).clamp_min(1e-6)
        wz_max_rad_s = (vw_m_s2 / speed_m_s).clamp_max(self.declared_wz_max_rad_s)
        return torch.stack(
            (vx_max_m_s, vx_min_m_s, vy_max_m_s, wz_max_rad_s, brake_m_s2, accel_m_s2, vw_m_s2),
            dim=1,
        )
