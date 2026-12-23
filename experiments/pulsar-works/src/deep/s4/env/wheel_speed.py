"""Per-episode wheel cap draws and in-place schedule updates."""

from typing import Literal

import torch
from torch import Tensor

from deep.s4.env.actuator_curves import (
    WHEEL_NO_LOAD_SPEED_RAD_S,
    WHEEL_STALL_TORQUE_NM,
    wheel_dc_limits_nm,
)
from deep.s4.env.config import WheelSpeedCapConfig

WheelCapMode = Literal["clip", "torque_line", "dual_mix"]


class WheelSpeedCaps:
    """Maintain one applied cap per robot in the actuator's live tensor.

    Parameters
    ----------
    config : WheelSpeedCapConfig
        Range, start cap, anneal fraction, and base cap model.
    applied_rad_s : Tensor
        float32 (num_envs, 4) live tensor updated in place for CUDA-graph compatibility.
    seed : int
        Generator seed for per-robot cap (and optional dual-mix model) draws.
    model : WheelCapMode | None, optional
        Override ``config.model``; ``"dual_mix"`` assigns each resetting robot to
        ``"torque_line"`` with probability ``dual_mix_torque_line_share`` (default 0.5)
        and ``"clip"`` otherwise.
    dual_mix_torque_line_share : float, optional
        Fraction of resetting robots assigned to ``"torque_line"`` under ``"dual_mix"``.
    """

    def __init__(
        self,
        config: WheelSpeedCapConfig,
        applied_rad_s: Tensor,
        seed: int,
        *,
        model: WheelCapMode | None = None,
        dual_mix_torque_line_share: float = 0.5,
    ) -> None:
        resolved_model: WheelCapMode = config.model if model is None else model
        if resolved_model not in ("clip", "torque_line", "dual_mix"):
            raise ValueError("wheel cap model must be clip, torque_line, or dual_mix")
        if not 0.0 <= dual_mix_torque_line_share <= 1.0:
            raise ValueError("dual_mix_torque_line_share must be in [0, 1]")
        self.config = config
        self.model: WheelCapMode = resolved_model
        self.dual_mix_torque_line_share = dual_mix_torque_line_share
        self.applied_rad_s = applied_rad_s
        self.draw_rad_s = torch.full_like(applied_rad_s[:, :1], config.start_rad_s)
        self.is_torque_line = torch.full(
            (applied_rad_s.shape[0],),
            resolved_model == "torque_line",
            dtype=torch.bool,
            device=applied_rad_s.device,
        )
        self.generator = torch.Generator(device=applied_rad_s.device).manual_seed(seed)
        self.progress = 0.0
        self.applied_rad_s.fill_(config.start_rad_s)

    def reset(self, mask: Tensor) -> None:
        """Redraw the caps (and dual-mix law) for resetting rows of the bool (robots,) mask."""
        lower_rad_s, upper_rad_s = self.config.range_rad_s
        draws_rad_s = torch.empty_like(self.draw_rad_s).uniform_(
            lower_rad_s, upper_rad_s, generator=self.generator
        )
        self.draw_rad_s.copy_(torch.where(mask[:, None], draws_rad_s, self.draw_rad_s))
        if self.model == "dual_mix":
            mode_draws = (
                torch.rand(
                    self.is_torque_line.shape,
                    generator=self.generator,
                    device=self.is_torque_line.device,
                )
                < self.dual_mix_torque_line_share
            )
            self.is_torque_line.copy_(torch.where(mask, mode_draws, self.is_torque_line))
        self._apply()

    def schedule(self, training_fraction: float) -> None:
        """Update applied caps at the current fraction of the PPO fine-tune."""
        self.progress = min(1.0, training_fraction / self.config.anneal_fraction)
        self._apply()

    def _apply(self) -> None:
        self.applied_rad_s.copy_(
            self.config.start_rad_s + (self.draw_rad_s - self.config.start_rad_s) * self.progress
        )

    def effective_no_load_rad_s(
        self, base_no_load_rad_s: float = WHEEL_NO_LOAD_SPEED_RAD_S
    ) -> Tensor:
        """Return float (robots, 4) no-load speeds for each robot's active wheel law."""
        base = torch.full_like(self.applied_rad_s, base_no_load_rad_s)
        return torch.where(self.is_torque_line[:, None], self.applied_rad_s, base)

    def effective_driving_cap_rad_s(self) -> Tensor:
        """Return float (robots, 4) driving cutoff speeds (inf for torque_line robots)."""
        infinity = torch.full_like(self.applied_rad_s, float("inf"))
        return torch.where(self.is_torque_line[:, None], infinity, self.applied_rad_s)

    def wheel_torque_limits_nm(
        self,
        wheel_speed_rad_s: Tensor,
        torque_scale: Tensor | float = 1.0,
        speed_scale: Tensor | float = 1.0,
    ) -> tuple[Tensor, Tensor]:
        """Return per-robot (lower, upper) wheel torque limits (N m) under the active law."""
        return wheel_dc_limits_nm(
            wheel_speed_rad_s,
            WHEEL_STALL_TORQUE_NM * torque_scale,
            self.effective_no_load_rad_s() * speed_scale,
            self.effective_driving_cap_rad_s(),
        )
