"""Selectable D87 constraints in cost registry order."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from deep.s4.constraints.barrier import BarrierConstraint
from deep.s4.constraints.base import ConstraintMethod


@dataclass(frozen=True, kw_only=True)
class PidConfig:
    """Per-cost PID gains, exponential smoothing coefficient and multiplier cap."""

    kp: float
    ki: float
    kd: float
    smoothing: float
    max_multiplier: float


class AdaptiveConstraint(nn.Module, ConstraintMethod):
    """Store discounted cost estimates and budgets as checkpointable (cost_count,) buffers."""

    def __init__(self, budgets: Tensor) -> None:
        super().__init__()
        self.register_buffer("budgets", budgets.float())
        self.register_buffer("estimates", torch.zeros_like(self.budgets))
        self.register_buffer("weights", torch.zeros_like(self.budgets))

    def cost_weights(self) -> Tensor:
        """Return (cost_count,) weights for PPO advantage mixing."""
        return self.weights

    def update(self, episode_cost_estimates: Tensor) -> None:
        """Store (cost_count,) discounted estimate at episode start."""
        self.estimates.copy_(episode_cost_estimates.detach())


class PidLagrangian(AdaptiveConstraint):
    """Use proportional, integral and positive derivative feedback per budget."""

    def __init__(self, budgets: Tensor, config: PidConfig) -> None:
        super().__init__(budgets)
        if min(config.kp, config.ki, config.kd) < 0 or not 0 <= config.smoothing < 1:
            raise ValueError("PID gains must be nonnegative and smoothing in [0, 1)")
        if config.max_multiplier <= 0:
            raise ValueError("max_multiplier must be positive")
        self.config = config
        self.register_buffer("integral", torch.zeros_like(self.budgets))
        self.register_buffer("proportional", torch.zeros_like(self.budgets))
        self.register_buffer("previous", torch.zeros_like(self.budgets))

    def multipliers(self) -> Tensor:
        """Return the learned multiplier for each cost."""
        return self.cost_weights()

    def update(self, episode_cost_estimates: Tensor) -> None:
        """Update (cost_count,) multiplier weights from episode cost estimates."""
        super().update(episode_cost_estimates)
        cfg = self.config
        error = self.estimates - self.budgets
        self.integral.add_(cfg.ki * error).clamp_(0, cfg.max_multiplier)
        self.proportional.lerp_(error, 1 - cfg.smoothing)
        filtered = self.previous.lerp(self.estimates, 1 - cfg.smoothing)
        derivative = (filtered - self.previous).clamp_min(0)
        self.previous.copy_(filtered)
        self.weights.copy_(
            (cfg.kp * self.proportional + self.integral + cfg.kd * derivative).clamp(
                0, cfg.max_multiplier
            )
        )


class IpoConstraint(AdaptiveConstraint):
    """Add a log barrier with a tangent extension for infeasible iterates."""

    def __init__(self, budgets: Tensor, *, barrier_scale: float, minimum_slack: float) -> None:
        super().__init__(budgets)
        if min(barrier_scale, minimum_slack) <= 0:
            raise ValueError("IPO barrier_scale and minimum_slack must be positive")
        self.barrier_scale, self.minimum_slack = barrier_scale, minimum_slack

    def extra_policy_loss(self, probability_ratio: Tensor, cost_advantages: Tensor) -> Tensor:
        """Penalize the estimated costs after a (batch,) importance-ratio policy change."""
        delta = ((probability_ratio[:, None] - 1) * cost_advantages).mean(0)
        slack = self.budgets - self.estimates - delta
        safe = slack.clamp_min(self.minimum_slack)
        return self.barrier_scale * (-safe.log() + (safe - slack) / safe).sum()


class P3oConstraint(AdaptiveConstraint):
    """Add a rectified penalty on each surrogate cost budget violation."""

    def __init__(self, budgets: Tensor, *, penalty_scale: float) -> None:
        super().__init__(budgets)
        if penalty_scale <= 0:
            raise ValueError("P3O penalty_scale must be positive")
        self.penalty_scale = penalty_scale

    def extra_policy_loss(self, probability_ratio: Tensor, cost_advantages: Tensor) -> Tensor:
        """Penalize the positive cost excess predicted by the importance-ratio surrogate."""
        delta = ((probability_ratio[:, None] - 1) * cost_advantages).mean(0)
        return self.penalty_scale * (self.estimates + delta - self.budgets).relu().sum()


class CatConstraint(AdaptiveConstraint):
    """Take the maximum normalized violation probability across the active costs."""

    def __init__(self, thresholds: Tensor, *, scales: Tensor, max_probabilities: Tensor) -> None:
        super().__init__(thresholds)
        if (scales <= 0).any() or ((max_probabilities < 0) | (max_probabilities > 1)).any():
            raise ValueError("CaT scales must be positive and maximum probabilities in [0, 1]")
        self.register_buffer("scales", scales)
        self.register_buffer("max_probabilities", max_probabilities)

    def termination_probabilities(self, step_costs: Tensor) -> Tensor:
        """Return (num_envs,) termination probabilities for (num_envs, cost_count) costs."""
        violations = ((step_costs - self.budgets) / self.scales).clamp(0, 1)
        return (violations * self.max_probabilities).amax(dim=1)


class BarrierCatConstraint(BarrierConstraint):
    """Keep fixed PPO penalties and apply CaT to per-tick cost thresholds."""

    def __init__(
        self,
        cost_names: Sequence[str],
        penalty_weights: Mapping[str, float],
        budgets: Mapping[str, float],
        cat: CatConstraint,
    ) -> None:
        super().__init__(cost_names, penalty_weights, budgets)
        self.cat = cat

    def termination_probabilities(self, step_costs: Tensor) -> Tensor:
        """Delegate per-robot probabilities to the CaT rule."""
        return self.cat.termination_probabilities(step_costs)
