"""A4 stand deadband and A7 push hold (D46)."""

import math
from typing import Optional

import torch
from torch import Tensor, nn

from deep.s3.limiter.config import PushHoldConfig, StandConfig, dwell_ticks


class StandDeadband(nn.Module):
    """A4: a stick inside the deadband on every axis becomes u = 0 with the stand flag set."""

    deadband: Tensor

    def __init__(self, config: StandConfig) -> None:
        super().__init__()
        self.register_buffer("deadband", torch.tensor(config.deadband, dtype=torch.float32))

    def forward(self, command: Tensor) -> tuple[Tensor, Tensor]:
        """Return (target (batch, 3), is_standing bool (batch,)) for a stick ``command``."""
        is_standing = (command.abs() <= self.deadband).all(dim=1)
        target = torch.where(is_standing[:, None], 0.0, command)
        return target, is_standing


class PushHold(nn.Module):
    """A7: after push_recent crosses the threshold, hold a lower speed cap for ``hold_s``."""

    hold_remaining_s: Tensor
    hold_remaining_ticks: Tensor

    def __init__(self, config: PushHoldConfig, batch_size: int, tick_s: float) -> None:
        super().__init__()
        self.probability_threshold = float(config.probability_threshold)
        self.hold_s = float(config.hold_s)
        self.tick_s = float(tick_s)
        self.use_integer_ticks = config.use_integer_ticks and math.isfinite(config.hold_s)
        self.hold_ticks = dwell_ticks(config.hold_s, tick_s) if self.use_integer_ticks else 0
        self.register_buffer("hold_remaining_s", torch.zeros(batch_size))
        self.register_buffer(
            "hold_remaining_ticks", torch.zeros(batch_size, dtype=torch.int64), persistent=False
        )

    @torch.jit.export
    def reset(self, is_reset: Optional[Tensor] = None) -> None:
        """Clear the hold for all environments or where ``is_reset`` (batch,) is true."""
        if is_reset is None:
            self.hold_remaining_s.zero_()
            self.hold_remaining_ticks.zero_()
        else:
            self.hold_remaining_s.masked_fill_(is_reset, 0.0)
            self.hold_remaining_ticks.masked_fill_(is_reset, 0)

    def forward(self, push_probability: Tensor, period_s: Optional[Tensor] = None) -> Tensor:
        """Update the timer with S2's push_recent (batch,) and return is_holding bool (batch,)."""
        is_pushed = push_probability > self.probability_threshold
        if self.use_integer_ticks and period_s is None:
            counted_down = (self.hold_remaining_ticks - 1).clamp_min(0)
            remaining_ticks = torch.where(is_pushed, self.hold_ticks, counted_down)
            self.hold_remaining_ticks.copy_(remaining_ticks)
            return remaining_ticks > 0
        if period_s is None:
            counted_down_s = self.hold_remaining_s - self.tick_s
        else:
            counted_down_s = self.hold_remaining_s - period_s
        counted_down_s = counted_down_s.clamp_min(0.0)
        remaining_s = torch.where(
            is_pushed, torch.full_like(counted_down_s, self.hold_s), counted_down_s
        )
        self.hold_remaining_s.copy_(remaining_s)
        return remaining_s > 0
