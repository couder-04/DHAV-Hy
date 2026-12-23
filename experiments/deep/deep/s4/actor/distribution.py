"""The tanh-squashed Gaussian action distribution of B0 (A2, D96; Pipeline page s4-st-q5).

a = B tanh(z), z ~ N(mu, sigma_z^2), with B the per-action bound in action units, so every
sample lies exactly inside (-B, B) and the log-probability carries the change of variables:
log pi(a) = sum_i [ log N(z_i) - log B_i - log(1 - tanh^2 z_i) ].
PPO stores z, so the ratio uses the same z and never inverts tanh.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional

LOG_TWO = math.log(2.0)


def log_one_minus_tanh_squared(pre_squash: Tensor) -> Tensor:
    """Return log(1 - tanh^2 z) = 2 (log 2 - z - softplus(-2 z)), stable for large |z|."""
    return 2.0 * (LOG_TWO - pre_squash - functional.softplus(-2.0 * pre_squash))


@dataclass(frozen=True)
class TanhGaussian:
    """A batch of tanh-squashed Gaussians.

    Attributes
    ----------
    mean : Tensor
        float32 (batch, action_count) mean of z.
    pre_squash_std : Tensor
        float32 (batch, action_count) standard deviation of z (positive).
    action_bounds : Tensor
        float32 (action_count,) bound B of each action, in action units.
    """

    mean: Tensor
    pre_squash_std: Tensor
    action_bounds: Tensor

    def sample(self) -> tuple[Tensor, Tensor]:
        """Return (actions, pre_squash) samples, each float32 (batch, action_count)."""
        pre_squash = self.mean + self.pre_squash_std * torch.randn_like(self.mean)
        return self.squash(pre_squash), pre_squash

    def squash(self, pre_squash: Tensor) -> Tensor:
        """Map z to actions B tanh(z)."""
        return self.action_bounds * torch.tanh(pre_squash)

    def log_prob(self, pre_squash: Tensor) -> Tensor:
        """Return float32 (batch,) log pi(a) of the actions a = B tanh(z) for the given z."""
        gaussian = torch.distributions.Normal(self.mean, self.pre_squash_std)
        log_density = (
            gaussian.log_prob(pre_squash)
            - torch.log(self.action_bounds)
            - log_one_minus_tanh_squared(pre_squash)
        )
        return log_density.sum(dim=-1)

    def entropy(self) -> Tensor:
        """Return float32 (batch,) entropy of z, the usual stand-in for the squashed entropy.

        The squashed entropy has no closed form; the Gaussian entropy is what the
        entropy bonus raises or lowers, and the sigma cap bounds it anyway.
        """
        return torch.distributions.Normal(self.mean, self.pre_squash_std).entropy().sum(dim=-1)

    def deterministic_actions(self) -> Tensor:
        """Return the exported action B tanh(mu), float32 (batch, action_count)."""
        return self.squash(self.mean)
