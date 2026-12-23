"""D49 safe mode: careful caps when S2 looks unreliable, left only with hysteresis.

Enter when any Gaussian head's ensemble spread exceeds its threshold, or when
the risk upper bound (p_fall mean + spread) stays above eps for longer than
``risk_dwell_s``. Leave only after every spread is below ``exit_fraction`` x
its threshold and the risk upper bound below ``exit_fraction`` x eps for
``exit_dwell_s``. The round 3 surprise / ground-change signal is not an S2
head yet, so it is not an input here.
"""

from typing import Optional

import torch
from torch import Tensor, nn

from deep.s3.limiter.config import SafeModeConfig


class SafeMode(nn.Module):
    """Track the safe-mode flag per environment, bool (batch,)."""

    def __init__(
        self, config: SafeModeConfig, batch_size: int, *, tick_s: float, risk_budget: float
    ) -> None:
        super().__init__()
        self.register_buffer(
            "spread_threshold", torch.tensor(config.spread_threshold, dtype=torch.float32)
        )
        self.risk_dwell_s = float(config.risk_dwell_s)
        self.exit_fraction = float(config.exit_fraction)
        self.exit_dwell_s = float(config.exit_dwell_s)
        self.tick_s = float(tick_s)
        self.risk_budget = float(risk_budget)
        self.register_buffer("is_safe", torch.zeros(batch_size, dtype=torch.bool))
        self.register_buffer("risky_s", torch.zeros(batch_size))
        self.register_buffer("calm_s", torch.zeros(batch_size))

    @torch.jit.export
    def reset(self, is_reset: Optional[Tensor] = None) -> None:
        """Leave safe mode and clear the timers, for all or where ``is_reset`` is true."""
        if is_reset is None:
            self.is_safe.zero_()
            self.risky_s.zero_()
            self.calm_s.zero_()
        else:
            self.is_safe.masked_fill_(is_reset, False)
            self.risky_s.masked_fill_(is_reset, 0.0)
            self.calm_s.masked_fill_(is_reset, 0.0)

    def forward(self, ensemble_spread: Tensor, risk_upper: Tensor) -> Tensor:
        """Update with this tick's evidence and return is_safe bool (batch,).

        Parameters
        ----------
        ensemble_spread : (batch, GAUSS_HEAD_COUNT) S2 ensemble spread, head units.
        risk_upper : (batch,) p_fall mean + spread at the last governed u.
        """
        is_risky = risk_upper > self.risk_budget
        risky_s = torch.where(is_risky, self.risky_s + self.tick_s, torch.zeros_like(self.risky_s))
        has_wide_spread = (ensemble_spread > self.spread_threshold).any(dim=1)
        should_enter = has_wide_spread | (risky_s > self.risk_dwell_s)
        is_calm = (ensemble_spread <= self.exit_fraction * self.spread_threshold).all(dim=1) & (
            risk_upper <= self.exit_fraction * self.risk_budget
        )
        calm_s = torch.where(is_calm, self.calm_s + self.tick_s, torch.zeros_like(self.calm_s))
        may_leave = calm_s >= self.exit_dwell_s
        is_safe = should_enter | (self.is_safe & ~may_leave)
        # A fresh entry restarts the calm clock so leaving always needs a full dwell.
        calm_s = torch.where(should_enter, torch.zeros_like(calm_s), calm_s)
        self.is_safe.copy_(is_safe)
        self.risky_s.copy_(risky_s)
        self.calm_s.copy_(calm_s)
        return is_safe.clone()
