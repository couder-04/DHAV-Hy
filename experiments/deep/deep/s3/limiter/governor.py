"""A1 jerk-limited governor: u follows its target as an S-curve per axis (vx, vy, wz).

Per tick of length dt and per axis, with acceleration limit A and jerk limit J:

    e      = r - u - a dt                       (error after this tick's drift)
    e_stop = e - a |a| / (2 J)                  (error left once a is ramped to 0 at J)
    a_goal = sign(e_stop) min(A, sqrt(2 J |e_stop|))
    a     <- clamp(a + clamp(a_goal - a, -J dt, J dt), -A, A)
    u     <- u + a dt

``sqrt(2 J e)`` is the speed profile that arrives at the target with zero
acceleration under jerk J, so the command neither overshoots nor steps. When
the one-tick move onto the target is itself within J and A, u snaps onto it.
If A drops below |a| (a cap fell), the acceleration cap wins over the jerk
limit for that tick.
"""

from typing import Optional

import torch
from torch import Tensor, nn

from deep.s3.limiter.config import GovernorConfig


class JerkLimitedGovernor(nn.Module):
    """Hold the governed command u and its rate a per environment, float32 (batch, 3)."""

    def __init__(self, config: GovernorConfig, batch_size: int) -> None:
        super().__init__()
        self.tick_s = float(config.tick_s)
        self.register_buffer("jerk_max", torch.tensor(config.jerk_max, dtype=torch.float32))
        self.register_buffer("command", torch.zeros(batch_size, 3))
        self.register_buffer("command_rate", torch.zeros(batch_size, 3))

    @torch.jit.export
    def reset(self, is_reset: Optional[Tensor] = None) -> None:
        """Zero u and its rate, for all environments or where ``is_reset`` (batch,) is true."""
        if is_reset is None:
            self.command.zero_()
            self.command_rate.zero_()
        else:
            keep = (~is_reset).to(self.command.dtype)[:, None]
            self.command.mul_(keep)
            self.command_rate.mul_(keep)

    def forward(self, target: Tensor, accel_limit: Tensor) -> Tensor:
        """Advance one tick toward ``target`` (batch, 3) under ``accel_limit`` (batch, 3) >= 0.

        Returns
        -------
        Tensor (batch, 3)
            The new governed command u (m/s, m/s, rad/s).
        """
        tick_s = self.tick_s
        jerk_max = self.jerk_max
        rate = self.command_rate
        error = target - self.command - rate * tick_s
        error_after_stop = error - rate * rate.abs() / (2 * jerk_max)
        rate_goal = torch.sign(error_after_stop) * torch.minimum(
            accel_limit, torch.sqrt(2 * jerk_max * error_after_stop.abs())
        )
        rate_step = torch.clamp(rate_goal - rate, min=-jerk_max * tick_s, max=jerk_max * tick_s)
        new_rate = torch.clamp(rate + rate_step, min=-accel_limit, max=accel_limit)
        # Snap onto the target only when that one-tick move is itself within the
        # jerk and acceleration limits, so the measured u never steps.
        implied_rate = (target - self.command) / tick_s
        is_settled = ((implied_rate - rate).abs() <= jerk_max * tick_s) & (
            implied_rate.abs() <= torch.minimum(jerk_max * tick_s, accel_limit)
        )
        new_command = torch.where(is_settled, target, self.command + new_rate * tick_s)
        new_rate = torch.where(is_settled, torch.zeros_like(new_rate), new_rate)
        self.command.copy_(new_command)
        self.command_rate.copy_(new_rate)
        return new_command.clone()
