"""D49 safe mode: careful caps when S2 looks unreliable, left only with hysteresis.

Enter when any Gaussian head's ensemble spread exceeds its threshold, or when
the risk upper bound (p_fall mean + spread) stays above eps for longer than
``risk_dwell_s``. Leave only after every spread is below ``exit_fraction`` x
its threshold and the risk upper bound below ``exit_fraction`` x eps for
``exit_dwell_s``. The round 3 surprise / ground-change signal is not an S2
head yet, so it is not an input here.
"""

import math
from typing import Optional

import torch
from torch import Tensor, nn

from deep.s3.limiter.config import SafeModeConfig, dwell_ticks


class SafeMode(nn.Module):
    """Track the safe-mode flag per environment, bool (batch,)."""

    spread_threshold: Tensor
    exit_spread_threshold: Tensor
    is_safe: Tensor
    risky_s: Tensor
    calm_s: Tensor
    risky_ticks: Tensor
    calm_ticks: Tensor

    def __init__(
        self, config: SafeModeConfig, batch_size: int, *, tick_s: float, risk_budget: float
    ) -> None:
        super().__init__()
        spread_threshold = torch.tensor(config.spread_threshold, dtype=torch.float32)
        self.register_buffer("spread_threshold", spread_threshold)
        self.register_buffer(
            "exit_spread_threshold",
            float(config.exit_fraction) * spread_threshold,
            persistent=False,
        )
        self.risk_dwell_s = float(config.risk_dwell_s)
        self.exit_fraction = float(config.exit_fraction)
        self.exit_dwell_s = float(config.exit_dwell_s)
        self.tick_s = float(tick_s)
        self.risk_budget = float(risk_budget)
        self.exit_risk_budget = self.exit_fraction * self.risk_budget
        self.use_integer_ticks = config.use_integer_ticks
        self.risk_dwell_ticks = (
            dwell_ticks(config.risk_dwell_s, tick_s, strictly_longer=True)
            if config.use_integer_ticks and math.isfinite(config.risk_dwell_s)
            else torch.iinfo(torch.int64).max
        )
        self.exit_dwell_ticks = (
            dwell_ticks(config.exit_dwell_s, tick_s)
            if config.use_integer_ticks and math.isfinite(config.exit_dwell_s)
            else torch.iinfo(torch.int64).max
        )
        self.register_buffer("is_safe", torch.zeros(batch_size, dtype=torch.bool))
        self.register_buffer("risky_s", torch.zeros(batch_size))
        self.register_buffer("calm_s", torch.zeros(batch_size))
        self.register_buffer(
            "risky_ticks", torch.zeros(batch_size, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "calm_ticks", torch.zeros(batch_size, dtype=torch.int64), persistent=False
        )

    @torch.jit.export
    def reset(self, is_reset: Optional[Tensor] = None) -> None:
        """Leave safe mode and clear the timers, for all or where ``is_reset`` is true."""
        if is_reset is None:
            self.is_safe.zero_()
            self.risky_s.zero_()
            self.calm_s.zero_()
            self.risky_ticks.zero_()
            self.calm_ticks.zero_()
        else:
            self.is_safe.masked_fill_(is_reset, False)
            self.risky_s.masked_fill_(is_reset, 0.0)
            self.calm_s.masked_fill_(is_reset, 0.0)
            self.risky_ticks.masked_fill_(is_reset, 0)
            self.calm_ticks.masked_fill_(is_reset, 0)

    def _update_timers(
        self,
        is_risky: Tensor,
        is_calm: Tensor,
        has_wide_spread: Tensor,
        period_s: Optional[Tensor],
    ) -> tuple[Tensor, Tensor]:
        if self.use_integer_ticks and period_s is None:
            risky_ticks = torch.where(is_risky, self.risky_ticks + 1, 0)
            calm_ticks = torch.where(is_calm, self.calm_ticks + 1, 0)
            should_enter = has_wide_spread | (risky_ticks >= self.risk_dwell_ticks)
            may_leave = calm_ticks >= self.exit_dwell_ticks
            self.risky_ticks.copy_(risky_ticks)
            self.calm_ticks.copy_(torch.where(should_enter, 0, calm_ticks))
        else:
            if period_s is None:
                risky_time = self.risky_s + self.tick_s
                calm_time = self.calm_s + self.tick_s
            else:
                risky_time = self.risky_s + period_s
                calm_time = self.calm_s + period_s
            risky_s = torch.where(is_risky, risky_time, 0.0)
            calm_s = torch.where(is_calm, calm_time, 0.0)
            should_enter = has_wide_spread | (risky_s > self.risk_dwell_s)
            may_leave = calm_s >= self.exit_dwell_s
            self.risky_s.copy_(risky_s)
            self.calm_s.copy_(torch.where(should_enter, 0.0, calm_s))
        return should_enter, is_calm & may_leave

    def forward(
        self, ensemble_spread: Tensor, risk_upper: Tensor, period_s: Optional[Tensor] = None
    ) -> Tensor:
        """Update with this tick's evidence and return is_safe bool (batch,).

        Parameters
        ----------
        ensemble_spread : (batch, GAUSS_HEAD_COUNT) S2 ensemble spread, head units.
        risk_upper : (batch,) p_fall mean + spread at the last governed u.
        """
        is_risky = risk_upper > self.risk_budget
        has_wide_spread = (ensemble_spread > self.spread_threshold).any(dim=1)
        is_calm = (ensemble_spread <= self.exit_spread_threshold).all(dim=1) & (
            risk_upper <= self.exit_risk_budget
        )
        should_enter, may_leave = self._update_timers(is_risky, is_calm, has_wide_spread, period_s)
        is_safe = should_enter | (self.is_safe & ~may_leave)
        self.is_safe.copy_(is_safe)
        return is_safe
