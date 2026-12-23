"""The hook through which an arm adds a loss to B0's PPO update (D97 arms 4-1 and 4-2).

An extra loss sees the same minibatch and the actor's distribution as the PPO loss, adds its
own trainable parameters (for example auxiliary heads) to the one optimiser, and returns its
weighted loss terms. With no extra losses the update is B0's exactly.
"""

from collections.abc import Iterable
from typing import Protocol

from torch import Tensor, nn

from deep.s4.actor.distribution import TanhGaussian
from deep.s4.actor.network import SquashedGaussianActor

EXTRA_LOSS_PREFIX = "extra/"  # names of extra loss terms in the update's loss dictionary


class ExtraLoss(Protocol):
    """A weighted loss added to the PPO minibatch loss."""

    def parameters(self) -> Iterable[nn.Parameter]:
        """Return the trainable parameters this loss owns (none for an anchor)."""
        ...

    def __call__(
        self,
        minibatch: dict[str, Tensor],
        distribution: TanhGaussian,
        actor: SquashedGaussianActor,
    ) -> dict[str, Tensor]:
        """Return named scalar loss terms, already weighted; their sum joins the PPO loss."""
        ...
