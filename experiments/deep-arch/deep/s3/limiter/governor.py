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

    jerk_max: Tensor
    two_jerk_max: Tensor
    inv_two_jerk_max: Tensor
    jerk_step_default: Tensor
    neg_jerk_step_default: Tensor
    command: Tensor
    command_rate: Tensor

    def __init__(self, config: GovernorConfig, batch_size: int) -> None:
        super().__init__()
        self.tick_s = float(config.tick_s)
        self.inv_tick_s = 1.0 / self.tick_s
        self.use_directional_rate_limits = config.use_directional_rate_limits
        jerk_max = torch.tensor(config.jerk_max, dtype=torch.float32)
        self.register_buffer("jerk_max", jerk_max)
        self.register_buffer("two_jerk_max", 2.0 * jerk_max, persistent=False)
        self.register_buffer("inv_two_jerk_max", 0.5 / jerk_max, persistent=False)
        self.register_buffer("jerk_step_default", jerk_max * self.tick_s, persistent=False)
        self.register_buffer("neg_jerk_step_default", -jerk_max * self.tick_s, persistent=False)
        self.register_buffer("command", torch.zeros(batch_size, 3))
        self.register_buffer("command_rate", torch.zeros(batch_size, 3))

    @torch.jit.export
    def reset(self, is_reset: Optional[Tensor] = None) -> None:
        """Zero u and its rate, for all environments or where ``is_reset`` (batch,) is true."""
        if is_reset is None:
            self.command.zero_()
            self.command_rate.zero_()
        else:
            self.command.masked_fill_(is_reset[:, None], 0.0)
            self.command_rate.masked_fill_(is_reset[:, None], 0.0)

    def forward(
        self,
        target: Tensor,
        accel_limit: Tensor,
        accel_lower: Optional[Tensor] = None,
        period_s: Optional[Tensor] = None,
    ) -> Tensor:
        """Advance toward target under signed rate limits (batch, 3), in command units/s.

        ``accel_limit`` is the upper bound. If no lower bound is supplied the
        limits are symmetric.

        Returns
        -------
        Tensor (batch, 3)
            The new governed command u (m/s, m/s, rad/s).
        """
        rate = self.command_rate
        lower = -accel_limit if accel_lower is None else accel_lower
        delta_target = target - self.command
        if period_s is None:
            error = delta_target - rate * self.tick_s
            error_after_stop = error - rate * rate.abs() * self.inv_two_jerk_max
            rate_goal = torch.sign(error_after_stop) * torch.sqrt(
                self.two_jerk_max * error_after_stop.abs()
            )
            rate_goal = torch.clamp(rate_goal, min=lower, max=accel_limit)
            rate_step = torch.clamp(
                rate_goal - rate, min=self.neg_jerk_step_default, max=self.jerk_step_default
            )
            new_rate = torch.clamp(rate + rate_step, min=lower, max=accel_limit)
            # Snap onto the target only when that one-tick move is itself within the
            # jerk and acceleration limits, so the measured u never steps.
            implied_rate = delta_target * self.inv_tick_s
            is_settled = (
                ((implied_rate - rate).abs() <= self.jerk_step_default)
                & (implied_rate.abs() <= self.jerk_step_default)
                & (implied_rate >= lower)
                & (implied_rate <= accel_limit)
            )
            new_command = torch.where(is_settled, target, self.command + new_rate * self.tick_s)
        else:
            tick_s = period_s[:, None]
            jerk_step = self.jerk_max * tick_s
            error = delta_target - rate * tick_s
            error_after_stop = error - rate * rate.abs() * self.inv_two_jerk_max
            rate_goal = torch.sign(error_after_stop) * torch.sqrt(
                self.two_jerk_max * error_after_stop.abs()
            )
            rate_goal = torch.clamp(rate_goal, min=lower, max=accel_limit)
            rate_step = torch.clamp(rate_goal - rate, min=-jerk_step, max=jerk_step)
            new_rate = torch.clamp(rate + rate_step, min=lower, max=accel_limit)
            implied_rate = delta_target / tick_s
            is_settled = (
                ((implied_rate - rate).abs() <= jerk_step)
                & (implied_rate.abs() <= jerk_step)
                & (implied_rate >= lower)
                & (implied_rate <= accel_limit)
            )
            new_command = torch.where(is_settled, target, self.command + new_rate * tick_s)
        if self.use_directional_rate_limits:
            new_rate = torch.where(is_settled, implied_rate, new_rate)
        else:
            new_rate = torch.where(is_settled, 0.0, new_rate)
        self.command.copy_(new_command)
        self.command_rate.copy_(new_rate)
        return new_command
