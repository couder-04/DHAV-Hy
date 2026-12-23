"""The growing command region and the command ramp (D2, D10; Pipeline page s4-st-6)."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, kw_only=True)
class RegionConfig:
    """How the forward-speed region grows. All values required (no design numbers).

    Attributes
    ----------
    initial_top_m_s : float
        Top speed open at the start.
    step_m_s : float
        Growth per successful check.
    success_threshold : float
        Tracking success rate in the current top band needed to grow.
    """

    initial_top_m_s: float
    step_m_s: float
    success_threshold: float


class GrowingRegion:
    """Top of the forward-speed region; grows while tracking at its top succeeds."""

    def __init__(self, config: RegionConfig, top_speed_m_s: float) -> None:
        self.config = config
        self.top_speed_m_s = top_speed_m_s
        self.current_top_m_s = min(config.initial_top_m_s, top_speed_m_s)

    def update(self, top_band_success_rate: float) -> float:
        """Grow by one step if the success rate at the region top passes the threshold."""
        if top_band_success_rate >= self.config.success_threshold:
            self.current_top_m_s = min(
                self.current_top_m_s + self.config.step_m_s, self.top_speed_m_s
            )
        return self.current_top_m_s


class CommandRamp:
    """Move each robot's commanded vx towards its target, by a step or a ramp.

    Ramping robots change vx at ``ramp_rate_m_s2``; the others jump. `is_ramping` feeds the
    launch and brake phase of cost C7.
    """

    def __init__(
        self,
        env_count: int,
        ramp_rate_m_s2: float,
        *,
        include_final_ramp_tick: bool = True,
        device: torch.device | str = "cpu",
    ) -> None:
        self.ramp_rate_m_s2 = ramp_rate_m_s2
        self.include_final_ramp_tick = include_final_ramp_tick
        self.current = torch.zeros(env_count, 3, device=device)
        self.target = torch.zeros(env_count, 3, device=device)
        self.is_ramped = torch.zeros(env_count, dtype=torch.bool, device=device)

    def reset(self, env_mask: Tensor) -> None:
        """Clear current command, target and ramp flag for masked environments."""
        self.current.masked_fill_(env_mask[:, None], 0.0)
        self.target.masked_fill_(env_mask[:, None], 0.0)
        self.is_ramped.masked_fill_(env_mask, False)

    def set_targets(self, env_mask: Tensor, targets: Tensor, is_ramped: Tensor) -> None:
        """Give the masked robots new float (num_envs, 3) targets; ramped or stepped."""
        self.target.copy_(torch.where(env_mask[:, None], targets, self.target))
        self.is_ramped.copy_(torch.where(env_mask, is_ramped, self.is_ramped))
        is_stepped = env_mask & ~is_ramped
        self.current.copy_(torch.where(is_stepped[:, None], targets, self.current))

    def step(self, period_s: float | Tensor) -> tuple[Tensor, Tensor]:
        """Advance one tick; return (commands (num_envs, 3), is_ramping (num_envs,))."""
        self.current[:, 1:] = self.target[:, 1:]
        speed_gap_m_s = self.target[:, 0] - self.current[:, 0]
        max_change_m_s = self.ramp_rate_m_s2 * period_s
        change_m_s = speed_gap_m_s.clamp(-max_change_m_s, max_change_m_s)
        self.current[:, 0] = self.current[:, 0] + change_m_s
        if self.include_final_ramp_tick:
            is_ramping = self.is_ramped & (change_m_s != 0)
        else:
            is_ramping = self.is_ramped & (speed_gap_m_s.abs() > max_change_m_s)
        return self.current.clone(), is_ramping
