"""What the limiter reads from the S2 belief vector: a fixed map from the 113 numbers.

The S2 belief vector (`deep.s2.belief_vector`, Pipeline page s4-st-in) is the one definition.
The limiter reads three tensors derived from it in physical units:

- ``gauss_mean`` and ``gauss_sigma`` (batch, GAUSS_HEAD_COUNT): every Gaussian head of
  ``deep.s2.targets.heads`` in table order (recorded, then derived). An amount head passes
  its (mu, sigma) through. A two-part head passes its mixture mean and spread, as
  ``deep.s2.networks.h1_parts._spike_predictions`` computes them:
  mean = p v + (1 - p) mu, spread = sqrt((1 - p) sigma^2 + p (1 - p) (v - mu)^2),
  with v the head's point-mass value from the S2 checkpoint;
- ``bern_probability`` (batch, BERN_HEAD_COUNT): every yes / no head, same order.

Units follow the truth row written by collect (`deep.s2.belief_vector.HEAD_UNITS`).
"""

import torch
from torch import Tensor, nn

from deep.s2.belief_vector import (
    GAUSSIAN_HEAD_NAMES,
    PROBABILITY_HEAD_NAMES,
    S2_BELIEF_SIZE,
    TWO_PART_HEAD_NAMES,
    belief_column,
)

GAUSS_HEAD_NAMES = GAUSSIAN_HEAD_NAMES
BERN_HEAD_NAMES = PROBABILITY_HEAD_NAMES
GAUSS_HEAD_COUNT = len(GAUSS_HEAD_NAMES)
BERN_HEAD_COUNT = len(BERN_HEAD_NAMES)
# The limiter's own features (risk head input): mean, spread, probability = 101 numbers,
# not the 113-number S2 belief vector.
LIMITER_FEATURE_COUNT = 2 * GAUSS_HEAD_COUNT + BERN_HEAD_COUNT


def gauss_column(name: str) -> int:
    """Return the column of a Gaussian head in ``gauss_mean`` / ``gauss_sigma``."""
    if name not in GAUSS_HEAD_NAMES:
        raise KeyError(f"{name} is not a Gaussian S2 head")
    return GAUSS_HEAD_NAMES.index(name)


def bern_column(name: str) -> int:
    """Return the column of a Bernoulli head in ``bern_probability``."""
    if name not in BERN_HEAD_NAMES:
        raise KeyError(f"{name} is not a Bernoulli S2 head")
    return BERN_HEAD_NAMES.index(name)


def _long(values: list[int]) -> Tensor:
    return torch.tensor(values, dtype=torch.long)


class LimiterBeliefView(nn.Module):
    """Map float (batch, 113) S2 belief vectors to the limiter's three tensors.

    Parameters
    ----------
    spike_values : Tensor
        float (len(TWO_PART_HEAD_NAMES),) point-mass value of each two-part head, in
        ``TWO_PART_HEAD_NAMES`` order and head units (the S2 checkpoint's ``spike_value``).
    """

    def __init__(self, spike_values: Tensor) -> None:
        super().__init__()
        if tuple(spike_values.shape) != (len(TWO_PART_HEAD_NAMES),):
            raise ValueError(f"spike_values needs {len(TWO_PART_HEAD_NAMES)} values")
        mean_columns = [belief_column(name, "mu") for name in GAUSS_HEAD_NAMES]
        sigma_columns = [belief_column(name, "sigma") for name in GAUSS_HEAD_NAMES]
        self.register_buffer("mean_columns", _long(mean_columns))
        self.register_buffer("sigma_columns", _long(sigma_columns))
        self.register_buffer(
            "two_part_positions", _long([gauss_column(name) for name in TWO_PART_HEAD_NAMES])
        )
        self.register_buffer(
            "two_part_probability_columns",
            _long([belief_column(name, "p") for name in TWO_PART_HEAD_NAMES]),
        )
        self.register_buffer(
            "probability_columns", _long([belief_column(name, "p") for name in BERN_HEAD_NAMES])
        )
        self.register_buffer("spike_values", spike_values.detach().float().clone())
        self.belief_size = S2_BELIEF_SIZE

    def forward(self, belief: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return (gauss_mean, gauss_sigma, bern_probability) in physical units.

        Shapes (batch, GAUSS_HEAD_COUNT) x2 and (batch, BERN_HEAD_COUNT) for a float
        (batch, S2_BELIEF_SIZE) belief.
        """
        if belief.shape[-1] != self.belief_size:
            raise ValueError("the S2 belief must have S2_BELIEF_SIZE columns")
        mean = torch.index_select(belief, 1, self.mean_columns)
        sigma = torch.index_select(belief, 1, self.sigma_columns)
        # Clip so a rounding error outside [0, 1] cannot make the variance negative (NaN sqrt).
        spike_probability = torch.index_select(
            belief, 1, self.two_part_probability_columns
        ).clamp(0.0, 1.0)
        off_spike_probability = 1.0 - spike_probability
        off_spike_mean = torch.index_select(mean, 1, self.two_part_positions)
        off_spike_sigma = torch.index_select(sigma, 1, self.two_part_positions)
        spike_values = self.spike_values.to(belief.dtype)
        mixture_mean = spike_probability * spike_values + off_spike_probability * off_spike_mean
        mixture_variance = (
            off_spike_probability * off_spike_sigma.square()
            + spike_probability * off_spike_probability * (spike_values - off_spike_mean).square()
        )
        mean = mean.index_copy(1, self.two_part_positions, mixture_mean)
        sigma = sigma.index_copy(1, self.two_part_positions, mixture_variance.clamp_min(0.0).sqrt())
        return mean, sigma, torch.index_select(belief, 1, self.probability_columns)


# Joint order of the S1 frame: per leg (FL, FR, RL, RR) hip, thigh, calf, wheel.
JOINT_GROUP_COLUMNS = {
    "hip": (0, 4, 8, 12),
    "thigh": (1, 5, 9, 13),
    "calf": (2, 6, 10, 14),
    "wheel": (3, 7, 11, 15),
}
