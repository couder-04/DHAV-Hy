"""A4 stand deadband and A7 push hold (D46)."""

from typing import Optional

import torch
from torch import Tensor, nn

from deep.s3.limiter.config import PushHoldConfig, StandConfig


class StandDeadband(nn.Module):
    """A4: a stick inside the deadband on every axis becomes u = 0 with the stand flag set."""

    def __init__(self, config: StandConfig) -> None:
        super().__init__()
        self.register_buffer("deadband", torch.tensor(config.deadband, dtype=torch.float32))

    def forward(self, command: Tensor) -> tuple[Tensor, Tensor]:
        """Return (target (batch, 3), is_standing bool (batch,)) for a stick ``command``."""
        is_standing = (command.abs() <= self.deadband).all(dim=1)
        target = torch.where(is_standing[:, None], torch.zeros_like(command), command)
        return target, is_standing


class PushHold(nn.Module):
    """A7: after push_recent crosses the threshold, hold a lower speed cap for ``hold_s``."""

    def __init__(self, config: PushHoldConfig, batch_size: int, tick_s: float) -> None:
        super().__init__()
        self.probability_threshold = float(config.probability_threshold)
        self.hold_s = float(config.hold_s)
        self.tick_s = float(tick_s)
        self.register_buffer("hold_remaining_s", torch.zeros(batch_size))

    @torch.jit.export
    def reset(self, is_reset: Optional[Tensor] = None) -> None:
        """Clear the hold for all environments or where ``is_reset`` (batch,) is true."""
        if is_reset is None:
            self.hold_remaining_s.zero_()
        else:
            self.hold_remaining_s.masked_fill_(is_reset, 0.0)

    def forward(self, push_probability: Tensor) -> Tensor:
        """Update the timer with S2's push_recent (batch,) and return is_holding bool (batch,)."""
        is_pushed = push_probability > self.probability_threshold
        counted_down_s = (self.hold_remaining_s - self.tick_s).clamp_min(0.0)
        remaining_s = torch.where(
            is_pushed, torch.full_like(counted_down_s, self.hold_s), counted_down_s
        )
        self.hold_remaining_s.copy_(remaining_s)
        return remaining_s > 0
