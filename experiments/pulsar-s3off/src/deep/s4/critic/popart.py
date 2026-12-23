"""PopArt value heads: one normalised linear output per term, statistics updated exactly.

PopArt (van Hasselt et al. 2016): each head predicts a normalised value n_k, the value is
V_k = sigma_k n_k + mu_k. When the return statistics change from (mu, sigma) to
(mu', sigma'), the head weights are rescaled so V_k is unchanged for every input:
w' = w sigma / sigma',  b' = (sigma b + mu - mu') / sigma'.
"""

import math

import torch
from torch import Tensor, nn


class PopArtHeads(nn.Module):
    """A linear layer of ``head_count`` value heads with per-head return statistics.

    Parameters
    ----------
    input_width : int
        Width of the trunk features.
    head_count : int
        Number of value heads (one per reward or cost term).
    statistics_step : float
        EMA step beta of the first and second return moments, in (0, 1].
    std_floor : float
        Smallest standard deviation used, so a constant return does not divide by zero.
    """

    return_mean: Tensor
    return_second_moment: Tensor
    return_std: Tensor

    def __init__(
        self,
        input_width: int,
        head_count: int,
        *,
        statistics_step: float,
        std_floor: float,
        init_from_first_batch: bool = False,
    ) -> None:
        super().__init__()
        if not 0.0 < statistics_step <= 1.0:
            raise ValueError("statistics_step must be in (0, 1]")
        if not 0.0 < std_floor < math.inf:
            raise ValueError("std_floor must be finite and positive")
        self.linear = nn.Linear(input_width, head_count)
        self.statistics_step = statistics_step
        self.std_floor = std_floor
        self.init_from_first_batch = init_from_first_batch
        self._statistics_updates = 0
        self.register_buffer("return_mean", torch.zeros(head_count))
        self.register_buffer("return_second_moment", torch.ones(head_count))
        self.register_buffer("return_std", torch.ones(head_count))

    def forward(self, features: Tensor) -> Tensor:
        """Return float32 (batch, head_count) normalised values from (batch, input_width)."""
        return self.linear(features)

    def unnormalise(self, normalised_values: Tensor) -> Tensor:
        """Map (batch, head_count) normalised values to values in each term's return units."""
        return normalised_values * self.return_std + self.return_mean

    def normalise(self, values: Tensor) -> Tensor:
        """Map (batch, head_count) values in return units to the normalised scale."""
        return (values - self.return_mean) / self.return_std

    @torch.no_grad()
    def update_statistics(
        self, returns: Tensor, *, init_from_first_batch: bool | None = None
    ) -> None:
        """Move the statistics towards a batch of float (batch, head_count) returns.

        The head weights are rescaled in the same step, so `unnormalise(forward(x))`
        returns the same values before and after the update. When ``init_from_first_batch``
        is enabled on a fresh head, the step uses ``max(beta, 1 / update_count)`` so the
        first batch initialises the moments directly before decaying into the EMA.
        """
        old_mean, old_std = self.return_mean.clone(), self.return_std.clone()
        use_warmup = (
            self.init_from_first_batch
            if init_from_first_batch is None
            else init_from_first_batch
        )
        if use_warmup:
            is_default_state = bool(
                torch.all(self.return_mean == 0.0) and torch.all(self.return_second_moment == 1.0)
            )
            if self._statistics_updates == 0 and not is_default_state:
                # Resumed checkpoint with populated moments: keep EMA instead of snapping.
                self._statistics_updates = max(1, round(1.0 / self.statistics_step))
                step = self.statistics_step
            else:
                self._statistics_updates += 1
                step = max(self.statistics_step, 1.0 / self._statistics_updates)
        else:
            step = self.statistics_step
        self.return_mean.mul_(1.0 - step).add_(step * returns.mean(dim=0))
        self.return_second_moment.mul_(1.0 - step).add_(step * returns.square().mean(dim=0))
        variance = (self.return_second_moment - self.return_mean.square()).clamp(min=0.0)
        self.return_std.copy_(variance.sqrt().clamp(min=self.std_floor))
        self.linear.weight.mul_((old_std / self.return_std).unsqueeze(1))
        self.linear.bias.copy_(
            (old_std * self.linear.bias + old_mean - self.return_mean) / self.return_std
        )
