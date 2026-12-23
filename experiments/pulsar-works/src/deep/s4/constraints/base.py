"""The hook interface every S4 cost-handling method implements (D58, D87).

B0 handles costs as fixed barrier penalties (Pipeline page s4-st-spec, section 1). The rung-4
arms swap in PID-Lagrangian, IPO, P3O or CaT (D87) behind this same interface, so PPO can call
the hooks without knowing which method runs.
"""

from abc import ABC, abstractmethod

import torch
from torch import Tensor


class ConstraintMethod(ABC):
    """Turn per-term cost signals into advantage weights, extra losses and terminations."""

    @abstractmethod
    def cost_weights(self) -> Tensor:
        """Return float32 (cost_count,) weights lambda_j in A = sum w A_k - sum lambda_j A_cj."""

    @abstractmethod
    def update(self, episode_cost_estimates: Tensor) -> None:
        """Adapt to float (cost_count,) discounted cost estimates J_Cj after a rollout.

        Lagrangian methods move lambda_j <- max(0, lambda_j + eta (J_Cj - d_j)) here.
        """

    def multipliers(self) -> Tensor | None:
        """Return per-cost lambda values when the method uses them."""
        return None

    def extra_policy_loss(self, probability_ratio: Tensor, cost_advantages: Tensor) -> Tensor:
        """Return a scalar loss added to the PPO loss (IPO log barrier, P3O penalty); 0 here.

        Parameters
        ----------
        probability_ratio : Tensor
            float (batch,) pi_new(a|s) / pi_old(a|s).
        cost_advantages : Tensor
            float (batch, cost_count) per-cost advantages.
        """
        del cost_advantages
        return probability_ratio.new_zeros(())

    def termination_probabilities(self, step_costs: Tensor) -> Tensor:
        """Return float (num_envs,) CaT-style termination probabilities; none here.

        Parameters
        ----------
        step_costs : Tensor
            float (num_envs, cost_count) per-tick cost values.
        """
        return torch.zeros(step_costs.shape[0], dtype=step_costs.dtype, device=step_costs.device)
