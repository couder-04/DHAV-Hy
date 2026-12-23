"""The asymmetric critic: a shared trunk with one PopArt value head per term (D70, D72).

The critic is training-only and reads privileged truth (Pipeline page s4-st-critic). Group
values are exact weighted sums of the term values, so groups need no heads of their own (D72).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from deep.s4.critic.popart import PopArtHeads

CRITIC_HIDDEN_SIZES = (1024, 512, 256)  # D100: B0 critic MLP 1024-512-256


@dataclass(frozen=True, kw_only=True)
class CriticConfig:
    """Shape and PopArt settings of the critic.

    Attributes
    ----------
    popart_statistics_step : float
        EMA step of the PopArt return statistics. Required: no design value.
    popart_std_floor : float
        Smallest return standard deviation per head. Required: no design value.
    hidden_sizes : tuple[int, ...]
        Trunk widths; D100 sets 1024-512-256 for B0 (arm 5-4 tests bigger).
    """

    popart_statistics_step: float
    popart_std_floor: float
    hidden_sizes: tuple[int, ...] = CRITIC_HIDDEN_SIZES


def build_mlp(input_width: int, hidden_sizes: Sequence[int]) -> nn.Sequential:
    """Return an ELU MLP from ``input_width`` through every hidden size (no output layer)."""
    layers: list[nn.Module] = []
    width = input_width
    for hidden_size in hidden_sizes:
        layers += [nn.Linear(width, hidden_size), nn.ELU()]
        width = hidden_size
    return nn.Sequential(*layers)


class PerTermCritic(nn.Module):
    """Shared trunk plus one PopArt value head per reward or cost term, in registry order."""

    def __init__(self, observation_size: int, head_count: int, config: CriticConfig) -> None:
        super().__init__()
        self.trunk = build_mlp(observation_size, config.hidden_sizes)
        self.heads = PopArtHeads(
            config.hidden_sizes[-1],
            head_count,
            statistics_step=config.popart_statistics_step,
            std_floor=config.popart_std_floor,
        )

    def forward(self, observations: Tensor) -> Tensor:
        """Return float32 (batch, head_count) normalised values from (batch, observation_size)."""
        return self.heads(self.trunk(observations))

    def values(self, observations: Tensor) -> Tensor:
        """Return float32 (batch, head_count) values in each term's return units."""
        return self.heads.unnormalise(self(observations))


def group_values(term_values: Tensor, reward_weights: Tensor, cost_weights: Tensor) -> Tensor:
    """Return float (batch, 2) group values: rewards sum_k w_k V_k and costs sum_j l_j V_cj.

    Parameters
    ----------
    term_values : Tensor
        float (batch, reward_count + cost_count), rewards first (registry order).
    reward_weights : Tensor
        float (reward_count,) mixing weights w_k.
    cost_weights : Tensor
        float (cost_count,) multipliers or barrier weights lambda_j.
    """
    reward_count = reward_weights.shape[0]
    reward_group = term_values[:, :reward_count] @ reward_weights
    cost_group = term_values[:, reward_count:] @ cost_weights
    return torch.stack((reward_group, cost_group), dim=1)
