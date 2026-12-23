"""Tiny vectorized S3 command governor for the Arch 3 hybrid policy.

Applies three stateless/one-buffer protections directly to the newest 60-d
observation frame with zero learned parameters:

1. Standstill deadband on ``(vx, vy, wz)``.
2. Tilt-based forward speed cap computed from planar projected gravity
   ``sqrt(gx^2 + gy^2)``, with zero cap on flat ground up to
   ``flat_tilt_rad`` and linear derating down to ``steep_vx_cap_m_s`` at
   ``steep_tilt_rad``.
3. Directional acceleration/braking slew on ``vx`` and symmetric slew on
   ``(vy, wz)`` so ``9 -> 0 m/s`` emergency stops stay within braking
   authority.
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn

DEFAULT_TICK_S = 0.02
DEFAULT_DEADBAND = (0.05, 0.05, 0.05)
DEFAULT_FLAT_TILT_RAD = math.radians(12.0)
DEFAULT_STEEP_TILT_RAD = math.radians(25.0)
DEFAULT_DECLARED_VX_MAX_M_S = 11.0
DEFAULT_STEEP_VX_CAP_M_S = 3.0
DEFAULT_ACCEL_M_S2 = 6.0
DEFAULT_BRAKE_M_S2 = 4.0
DEFAULT_LAT_M_S2 = 3.0
DEFAULT_YAW_RAD_S2 = 6.0


@dataclass(frozen=True, kw_only=True)
class TinyGovernorConfig:
    """Physical limits of ``TinyS3Governor``.

    Attributes
    ----------
    tick_s : float
        Policy period in seconds.
    deadband : tuple[float, float, float]
        Per-axis standstill deadband for ``(vx, vy, wz)`` in
        ``(m/s, m/s, rad/s)``; commands with magnitude at or below the
        deadband snap to ``0.0``.
    flat_tilt_rad : float
        Body/slope tilt angle below which no speed cap is applied (rad).
    steep_tilt_rad : float
        Tilt angle at which the forward speed cap reaches
        ``steep_vx_cap_m_s`` (rad).
    declared_vx_max_m_s : float
        Uncapped forward/reverse command ceiling on flat ground (m/s).
    steep_vx_cap_m_s : float
        Forward/reverse command cap at ``steep_tilt_rad`` and steeper (m/s).
    a_accel_m_s2 : float
        Maximum forward/reverse acceleration magnitude (m/s^2).
    a_brake_m_s2 : float
        Maximum braking deceleration magnitude toward zero speed (m/s^2).
    a_lat_m_s2 : float
        Symmetric lateral command slew limit (m/s^2).
    a_yaw_rad_s2 : float
        Symmetric yaw-rate command slew limit (rad/s^2).
    """

    tick_s: float = DEFAULT_TICK_S
    deadband: tuple[float, float, float] = DEFAULT_DEADBAND
    flat_tilt_rad: float = DEFAULT_FLAT_TILT_RAD
    steep_tilt_rad: float = DEFAULT_STEEP_TILT_RAD
    declared_vx_max_m_s: float = DEFAULT_DECLARED_VX_MAX_M_S
    steep_vx_cap_m_s: float = DEFAULT_STEEP_VX_CAP_M_S
    a_accel_m_s2: float = DEFAULT_ACCEL_M_S2
    a_brake_m_s2: float = DEFAULT_BRAKE_M_S2
    a_lat_m_s2: float = DEFAULT_LAT_M_S2
    a_yaw_rad_s2: float = DEFAULT_YAW_RAD_S2

    def __post_init__(self) -> None:
        """Validate physical ranges and positivity of governor limits."""
        if self.tick_s <= 0.0:
            raise ValueError("tick_s must be positive")
        if len(self.deadband) != 3 or any(value < 0.0 for value in self.deadband):
            raise ValueError("deadband must have three non-negative values")
        if not 0.0 <= self.flat_tilt_rad < self.steep_tilt_rad <= math.pi / 2.0:
            raise ValueError("require 0 <= flat_tilt_rad < steep_tilt_rad <= pi / 2")
        if not 0.0 < self.steep_vx_cap_m_s <= self.declared_vx_max_m_s:
            raise ValueError("require 0 < steep_vx_cap_m_s <= declared_vx_max_m_s")
        rates = (self.a_accel_m_s2, self.a_brake_m_s2, self.a_lat_m_s2, self.a_yaw_rad_s2)
        if any(rate <= 0.0 for rate in rates):
            raise ValueError("all slew rate limits must be positive")


class TinyS3Governor(nn.Module):
    """Vectorized, TorchScript-scriptable command governor with one state buffer.

    Holds only ``governed_command`` of shape ``(batch_size, 3)`` and zero
    learned parameters.
    """

    governed_command: Tensor

    def __init__(self, config: TinyGovernorConfig | None = None, batch_size: int = 1) -> None:
        super().__init__()
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        resolved = TinyGovernorConfig() if config is None else config
        self.config = resolved
        self.deadband_vx_m_s = float(resolved.deadband[0])
        self.deadband_vy_m_s = float(resolved.deadband[1])
        self.deadband_wz_rad_s = float(resolved.deadband[2])
        self.flat_tilt_sin = float(math.sin(resolved.flat_tilt_rad))
        steep_tilt_sin = float(math.sin(resolved.steep_tilt_rad))
        self.inv_tilt_span_sin = 1.0 / (steep_tilt_sin - self.flat_tilt_sin)
        self.declared_vx_max_m_s = float(resolved.declared_vx_max_m_s)
        self.vx_cap_drop_m_s = float(resolved.steep_vx_cap_m_s - resolved.declared_vx_max_m_s)
        self.accel_step_m_s = float(resolved.a_accel_m_s2 * resolved.tick_s)
        self.brake_step_m_s = float(resolved.a_brake_m_s2 * resolved.tick_s)
        self.lat_step_m_s = float(resolved.a_lat_m_s2 * resolved.tick_s)
        self.yaw_step_rad_s = float(resolved.a_yaw_rad_s2 * resolved.tick_s)
        self.register_buffer("governed_command", torch.zeros(batch_size, 3, dtype=torch.float32))

    @torch.jit.export
    def reset(self, is_reset: Optional[Tensor] = None) -> None:
        """Zero governed commands for all envs or where ``is_reset`` (batch,) is true."""
        if is_reset is None:
            self.governed_command.zero_()
        else:
            self.governed_command.masked_fill_(is_reset[:, None], 0.0)

    def forward(self, frame: Tensor) -> Tensor:
        """Return governed ``(vx, vy, wz)`` commands from the newest 60-d frame.

        Parameters
        ----------
        frame : Tensor
            float32 tensor ``(batch, 60)`` containing raw stick commands in
            columns ``0:3`` and projected gravity in columns ``6:9``.

        Returns
        -------
        Tensor
            float32 tensor ``(batch, 3)`` governed commands in
            ``(m/s, m/s, rad/s)``.
        """
        raw = frame[:, 0:3]
        vx = raw[:, 0] * (raw[:, 0].abs() > self.deadband_vx_m_s).to(raw.dtype)
        vy = raw[:, 1] * (raw[:, 1].abs() > self.deadband_vy_m_s).to(raw.dtype)
        wz = raw[:, 2] * (raw[:, 2].abs() > self.deadband_wz_rad_s).to(raw.dtype)
        gravity_xy = frame[:, 6:8]
        tilt_sin = torch.sqrt(
            gravity_xy[:, 0] * gravity_xy[:, 0] + gravity_xy[:, 1] * gravity_xy[:, 1]
        )
        tilt_alpha = ((tilt_sin - self.flat_tilt_sin) * self.inv_tilt_span_sin).clamp(0.0, 1.0)
        vx_cap = self.declared_vx_max_m_s + tilt_alpha * self.vx_cap_drop_m_s
        target_vx = vx.clamp(-vx_cap, vx_cap)
        prev = self.governed_command
        delta_vx = target_vx - prev[:, 0]
        is_braking = ((prev[:, 0] * delta_vx) < 0.0).to(raw.dtype)
        vx_step = self.accel_step_m_s + is_braking * (self.brake_step_m_s - self.accel_step_m_s)
        next_vx = prev[:, 0] + torch.clamp(delta_vx, -vx_step, vx_step)
        next_vy = prev[:, 1] + (vy - prev[:, 1]).clamp(-self.lat_step_m_s, self.lat_step_m_s)
        next_wz = prev[:, 2] + (wz - prev[:, 2]).clamp(-self.yaw_step_rad_s, self.yaw_step_rad_s)
        governed = torch.stack((next_vx, next_vy, next_wz), dim=1)
        self.governed_command.copy_(governed.detach())
        return governed
