"""The seven caps now (D42) from the careful S2 bounds (D38) and the robot stance (A2, A3)."""

import math

import torch
from torch import Tensor, nn

from deep.s0.physics import GRAVITY_M_S2
from deep.s1.frame_layout import FRAME_SLICES
from deep.s3.limiter.belief_layout import gauss_column
from deep.s3.limiter.config import LimiterConfig


def body_pitch_abs_rad(gravity_body_frame: Tensor) -> Tensor:
    """Return |pitch| (rad), shape (batch,), from the S1 down-pointing gravity (batch, 3).

    Level stance reads gravity (0, 0, -1); a nose-up or nose-down tilt moves
    part of it onto the body x axis.
    """
    level_part = torch.sqrt(
        gravity_body_frame[:, 1] * gravity_body_frame[:, 1]
        + gravity_body_frame[:, 2] * gravity_body_frame[:, 2]
    )
    return torch.atan2(gravity_body_frame[:, 0].abs(), level_part)


class CapEnvelope(nn.Module):
    """Compute vx_max, vx_min, vy_max, wz_max, a_brake_max, a_accel_max, vw_max per tick.

    Grip uses the lower bound mu - k sigma; braking also takes the ground-ahead
    drop, mu_worst = (1 - Delta) mu_lb (D38). Slope is the upper bound of
    |slope| from S2, or the body pitch from the S1 gravity vector when that is
    larger and ``is_gravity_pitch_used``. Delays (R-b) use upper bounds.
    """

    conformal_k: Tensor
    bound_columns: Tensor
    bound_k: Tensor

    def __init__(self, config: LimiterConfig) -> None:
        super().__init__()
        self.register_buffer(
            "conformal_k", torch.tensor(config.bounds.conformal_k, dtype=torch.float32)
        )
        conformal_k = config.bounds.conformal_k
        self.gravity_m_s2 = float(GRAVITY_M_S2)
        self.deg_to_rad = math.pi / 180.0
        self.half_pi = math.pi / 2.0
        self.ground_ahead_drop = float(config.bounds.ground_ahead_drop)
        self.one_minus_ground_drop = 1.0 - self.ground_ahead_drop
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
        self.half_track_width_m = 0.5 * self.track_width_m
        self.lean_max_rad = float(config.lean_max_rad)
        self.lean_cap_m_s2 = self.gravity_m_s2 * math.tan(self.lean_max_rad)
        self.static_nosedive_m_s2 = self.gravity_m_s2 * self.front_distance_m / self.height_m
        self.static_front_lift_m_s2 = self.gravity_m_s2 * self.rear_distance_m / self.height_m
        self.static_rollover_m_s2 = self.gravity_m_s2 * self.half_track_width_m / self.height_m
        self.declared_vx_min_m_s = float(config.declared.vx_min_m_s)
        self.declared_vx_max_m_s = float(config.declared.vx_max_m_s)
        self.declared_vy_max_m_s = float(config.declared.vy_max_m_s)
        self.declared_wz_max_rad_s = float(config.declared.wz_max_rad_s)
        self.has_stop_budget = config.stop_distance_budget_m is not None
        self.stop_distance_budget_m = float(config.stop_distance_budget_m or 0.0)
        self.is_gravity_pitch_used = bool(config.is_gravity_pitch_used)
        self.use_planar_command_speed = config.use_planar_command_speed
        self.clamp_adverse_slope = config.clamp_adverse_slope
        self.gravity_start = FRAME_SLICES["gravity_body_frame"].start
        self.gravity_stop = FRAME_SLICES["gravity_body_frame"].stop
        self.careful_grip = float(config.safe_mode.careful_grip)
        self.safe_speed_cap_m_s = float(config.safe_mode.speed_cap_m_s)
        self.push_speed_cap_m_s = float(config.push_hold.speed_cap_m_s)
        self.min_moving_vx_cap_m_s = float(config.min_moving_vx_cap_m_s)
        self.min_accel_cap_m_s2 = float(config.min_accel_cap_m_s2)
        self.min_brake_cap_m_s2 = float(config.min_brake_cap_m_s2)
        self.min_vw_cap_m_s2 = float(config.min_vw_cap_m_s2)
        self._init_b0(config)
        # Fixed order: 0 grip, 1 payload, 2 payload_z, 3 height, 4 cmd_delay_ms,
        # 5 obs_delay_ms, 6 slope, 7 side_slope, 8 vx_com, 9 vy_com.
        bound_columns = [
            self.grip_column,
            self.payload_column,
            self.payload_height_column,
            self.base_height_column,
            self.command_delay_column,
            self.observation_delay_column,
            self.slope_column,
            self.side_slope_column,
            self.vx_com_column,
            self.vy_com_column,
        ]
        self.register_buffer(
            "bound_columns", torch.tensor(bound_columns, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "bound_k",
            torch.tensor([conformal_k[col] for col in bound_columns], dtype=torch.float32),
            persistent=False,
        )

    def _init_b0(self, config: LimiterConfig) -> None:
        # D109 Q15-Q17; every switch off (and caps infinite) reproduces the older envelope.
        b0 = config.b0
        self.use_payload_height = b0 is not None and b0.use_payload_height
        self.use_slope_pitch_terms = b0 is not None and b0.use_slope_pitch_terms
        self.use_side_slope_rollover = b0 is not None and b0.use_side_slope_rollover
        self.robot_mass_kg = float(b0.robot_mass_kg) if b0 is not None else 1.0
        self.robot_mass_times_height = self.robot_mass_kg * self.height_m
        self.reverse_cap_m_s = float(b0.reverse_cap_m_s) if b0 is not None else float("inf")
        self.lateral_cap_m_s = float(b0.lateral_cap_m_s) if b0 is not None else float("inf")
        self.effective_vx_min_m_s = max(self.declared_vx_min_m_s, -self.reverse_cap_m_s)
        self.effective_vy_max_m_s = min(self.declared_vy_max_m_s, self.lateral_cap_m_s)
        self.vx_max_floor_m_s = min(self.min_moving_vx_cap_m_s, self.declared_vx_max_m_s)
        self.vx_min_ceiling_m_s = max(-self.min_moving_vx_cap_m_s, self.effective_vx_min_m_s)
        self.max_declared_translation_m_s = max(
            self.declared_vx_max_m_s, -self.effective_vx_min_m_s, self.effective_vy_max_m_s
        )
        self.effective_push_cap_m_s = min(
            self.push_speed_cap_m_s, self.max_declared_translation_m_s
        )
        self.effective_safe_cap_m_s = min(
            self.safe_speed_cap_m_s, self.max_declared_translation_m_s
        )
        self.payload_column = gauss_column("payload")
        self.payload_height_column = gauss_column("payload_z")
        self.base_height_column = gauss_column("height")
        self.side_slope_column = gauss_column("side_slope")

    def _adverse_angle_rad(self, slope_deg: Tensor, frame: Tensor) -> Tensor:
        slope_rad = slope_deg * self.deg_to_rad
        if self.is_gravity_pitch_used:
            slope_rad = torch.maximum(
                slope_rad, body_pitch_abs_rad(frame[:, self.gravity_start : self.gravity_stop])
            )
        # The grade formulas describe inclines through vertical.
        return slope_rad.clamp_max(self.half_pi) if self.clamp_adverse_slope else slope_rad

    def _stance_height_m(self, payload_lb: Tensor, upper: Tensor) -> Tensor:
        """CoM height (batch,), m; with a payload the worse of m_p = lb / ub (D109 Q15)."""
        # z_p above ground = base height + payload offset; higher is always worse.
        payload_height_m = upper[:, 3] + upper[:, 2]
        # h'(m_p) = h + (m_p / (m + m_p)) (z_p - h) is monotone in m_p >= 0,
        # so z_p >= h maximizes h' at m_p = ub and z_p < h maximizes h' at m_p = lb.
        worst_payload_kg = torch.where(
            payload_height_m >= self.height_m, upper[:, 1], payload_lb
        ).clamp_min(0.0)
        return (self.robot_mass_times_height + worst_payload_kg * payload_height_m) / (
            self.robot_mass_kg + worst_payload_kg
        )

    def _accelerations(
        self,
        payload_lb: Tensor,
        upper: Tensor,
        side_slope_deg: Tensor,
        grip_lb: Tensor,
        adverse_angle_rad: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if self.use_side_slope_rollover:
            side_rad = side_slope_deg * self.deg_to_rad
            if self.clamp_adverse_slope:
                side_rad = side_rad.clamp_max(self.half_pi)
            angles = torch.stack((adverse_angle_rad, side_rad), dim=1)
            cos_angles = torch.cos(angles)
            sin_angles = torch.sin(angles)
            cos_a, cos_s = cos_angles[:, 0], cos_angles[:, 1]
            sin_a, sin_s = sin_angles[:, 0], sin_angles[:, 1]
        else:
            cos_a = torch.cos(adverse_angle_rad)
            sin_a = torch.sin(adverse_angle_rad)
            cos_s = cos_a
            sin_s = sin_a

        grip_worst = self.one_minus_ground_drop * grip_lb
        brake_grip = self.gravity_m_s2 * (grip_worst * cos_a - sin_a)
        accel_grip = self.gravity_m_s2 * (grip_lb * cos_a - sin_a)

        if self.use_payload_height:
            inv_height = 1.0 / self._stance_height_m(payload_lb, upper)
            if self.use_slope_pitch_terms:
                cos_inv_h = cos_a * inv_height
                nosedive_m_s2 = self.gravity_m_s2 * (self.front_distance_m * cos_inv_h - sin_a)
                front_lift_m_s2 = self.gravity_m_s2 * (self.rear_distance_m * cos_inv_h - sin_a)
            else:
                nosedive_m_s2 = (self.gravity_m_s2 * self.front_distance_m) * inv_height
                front_lift_m_s2 = (self.gravity_m_s2 * self.rear_distance_m) * inv_height
            brake_m_s2 = torch.minimum(brake_grip, nosedive_m_s2)
            accel_m_s2 = torch.minimum(accel_grip, front_lift_m_s2)
            if self.use_side_slope_rollover:
                rollover_m_s2 = self.gravity_m_s2 * (
                    self.half_track_width_m * cos_s * inv_height - sin_s
                )
            else:
                rollover_m_s2 = (self.gravity_m_s2 * self.half_track_width_m) * inv_height
            vw_m_s2 = torch.minimum(self.gravity_m_s2 * grip_lb, rollover_m_s2).clamp_max(
                self.lean_cap_m_s2
            )
        else:
            if self.use_slope_pitch_terms:
                nosedive_m_s2 = self.static_nosedive_m_s2 * cos_a - self.gravity_m_s2 * sin_a
                front_lift_m_s2 = self.static_front_lift_m_s2 * cos_a - self.gravity_m_s2 * sin_a
                brake_m_s2 = torch.minimum(brake_grip, nosedive_m_s2)
                accel_m_s2 = torch.minimum(accel_grip, front_lift_m_s2)
            else:
                brake_m_s2 = brake_grip.clamp_max(self.static_nosedive_m_s2)
                accel_m_s2 = accel_grip.clamp_max(self.static_front_lift_m_s2)
            if self.use_side_slope_rollover:
                rollover_m_s2 = self.static_rollover_m_s2 * cos_s - self.gravity_m_s2 * sin_s
                vw_m_s2 = torch.minimum(self.gravity_m_s2 * grip_lb, rollover_m_s2).clamp_max(
                    self.lean_cap_m_s2
                )
            else:
                static_vw_cap = min(self.static_rollover_m_s2, self.lean_cap_m_s2)
                vw_m_s2 = (self.gravity_m_s2 * grip_lb).clamp_max(static_vw_cap)

        return (
            brake_m_s2.clamp_min(self.min_brake_cap_m_s2),
            accel_m_s2.clamp_min(self.min_accel_cap_m_s2),
            vw_m_s2.clamp_min(self.min_vw_cap_m_s2),
        )

    def _translation_cap_m_s(
        self, upper: Tensor, brake_m_s2: Tensor, holds: tuple[Tensor, Tensor]
    ) -> Tensor:
        is_safe_mode, is_push_hold = holds
        if self.has_stop_budget:
            delay_s = (upper[:, 4] + upper[:, 5]).clamp_min(0.0) * 0.001
            safe_decel = brake_m_s2.clamp_min(1e-12)
            root = torch.sqrt(delay_s * delay_s + (2.0 * self.stop_distance_budget_m) / safe_decel)
            cap_m_s = torch.where(brake_m_s2 > 0.0, safe_decel * (root - delay_s), 0.0)
            cap_m_s = torch.where(
                is_push_hold, cap_m_s.clamp_max(self.push_speed_cap_m_s), cap_m_s
            )
            return torch.where(is_safe_mode, cap_m_s.clamp_max(self.safe_speed_cap_m_s), cap_m_s)
        cap_m_s = torch.where(
            is_push_hold, self.effective_push_cap_m_s, self.max_declared_translation_m_s
        ).to(brake_m_s2.dtype)
        return torch.where(is_safe_mode, cap_m_s.clamp_max(self.effective_safe_cap_m_s), cap_m_s)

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
        selected_mean = torch.index_select(mean, 1, self.bound_columns)
        margin = torch.index_select(sigma, 1, self.bound_columns) * self.bound_k
        lower = selected_mean[:, :2] - margin[:, :2]
        upper = selected_mean[:, :6] + margin[:, :6]
        abs_upper = selected_mean[:, 6:].abs() + margin[:, 6:]
        grip_lb = lower[:, 0].clamp_min(0.0)
        grip_lb = torch.where(holds[0], grip_lb.clamp_max(self.careful_grip), grip_lb)
        adverse_angle_rad = self._adverse_angle_rad(abs_upper[:, 0], frame)
        brake_m_s2, accel_m_s2, vw_m_s2 = self._accelerations(
            lower[:, 1], upper, abs_upper[:, 1], grip_lb, adverse_angle_rad
        )
        translation_m_s = self._translation_cap_m_s(upper, brake_m_s2, holds)
        vx_max_m_s = translation_m_s.clamp_max(self.declared_vx_max_m_s)
        vx_min_m_s = (-translation_m_s).clamp_min(self.effective_vx_min_m_s)
        if self.min_moving_vx_cap_m_s > 0.0:
            vx_max_m_s = vx_max_m_s.clamp_min(self.vx_max_floor_m_s)
            vx_min_m_s = vx_min_m_s.clamp_max(self.vx_min_ceiling_m_s)
        vy_max_m_s = translation_m_s.clamp_max(self.effective_vy_max_m_s)
        speed_ub_m_s = torch.hypot(abs_upper[:, 2], abs_upper[:, 3])
        if self.use_planar_command_speed:
            previous_speed_m_s = torch.hypot(previous_command[:, 0], previous_command[:, 1])
        else:
            previous_speed_m_s = previous_command[:, 0].abs()
        speed_m_s = torch.maximum(speed_ub_m_s, previous_speed_m_s).clamp_min(1e-6)
        wz_max_rad_s = (vw_m_s2 / speed_m_s).clamp_max(self.declared_wz_max_rad_s)
        return torch.stack(
            (vx_max_m_s, vx_min_m_s, vy_max_m_s, wz_max_rad_s, brake_m_s2, accel_m_s2, vw_m_s2),
            dim=1,
        )
