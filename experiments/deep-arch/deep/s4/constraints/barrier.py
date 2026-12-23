"""B0's cost method: every cost is a fixed barrier penalty (Pipeline page s4-st-spec, section 1).

With fixed weights the mixed advantage A = sum_k w_k A_k - sum_j lambda_j A_cj is the
advantage of the penalised reward r - sum_j lambda_j c_j, which is how B0 runs the costs.
"""

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor

from deep.s4.constraints.base import ConstraintMethod


class BarrierConstraint(ConstraintMethod):
    """Fixed per-cost weights; budgets are kept only to report violations.

    Parameters
    ----------
    cost_names : Sequence[str]
        Cost term names in registry order.
    penalty_weights : Mapping[str, float]
        Non-negative weight per cost name; every cost must have one (required config:
        D76 keeps the team's barrier weights until the rung-4 experiment).
    budgets : Mapping[str, float]
        Budget d_j per cost name (required config), used by `violations`.
    """

    def __init__(
        self,
        cost_names: Sequence[str],
        penalty_weights: Mapping[str, float],
        budgets: Mapping[str, float],
    ) -> None:
        missing = [
            name for name in cost_names if name not in penalty_weights or name not in budgets
        ]
        if missing:
            raise ValueError(f"barrier weights or budgets missing for {missing}")
        if any(penalty_weights[name] < 0 for name in cost_names):
            raise ValueError("barrier weights must be non-negative")
        self.cost_names = tuple(cost_names)
        self._weights = torch.tensor(
            [penalty_weights[name] for name in cost_names], dtype=torch.float32
        )
        self._budgets = torch.tensor([budgets[name] for name in cost_names], dtype=torch.float32)
        self.last_cost_estimates = torch.zeros(len(cost_names))

    def cost_weights(self) -> Tensor:
        """Return the fixed float32 (cost_count,) barrier weights."""
        return self._weights

    def multipliers(self) -> Tensor:
        """Return the fixed multiplier for each cost."""
        return self.cost_weights()

    def update(self, episode_cost_estimates: Tensor) -> None:
        """Keep the latest estimates for reporting; barrier weights never move."""
        self.last_cost_estimates = episode_cost_estimates.detach().float().cpu()

    def violations(self) -> Tensor:
        """Return float32 (cost_count,) max(0, J_Cj - d_j) of the latest estimates."""
        return (self.last_cost_estimates - self._budgets).clamp(min=0.0)
