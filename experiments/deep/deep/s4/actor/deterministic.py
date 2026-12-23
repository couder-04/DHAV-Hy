"""The exported actor: the mean action B tanh(mu) of a trained squashed-Gaussian actor.

TorchScript cannot script `SquashedGaussianActor.forward` (it returns a `TanhGaussian`
dataclass), so the export wraps the same trunk, mean head and bounds in this module. It
shares their parameters, drops the spread (not used at test time) and equals
`SquashedGaussianActor.act_deterministic` exactly.
"""

import torch
from torch import Tensor, nn

from deep.s4.actor.network import SquashedGaussianActor


class DeterministicActor(nn.Module):
    """Map float32 (batch, observation_size) actor inputs to (batch, action_count) actions."""

    def __init__(self, actor: SquashedGaussianActor) -> None:
        super().__init__()
        self.trunk = actor.trunk
        self.mean_head = actor.mean_head
        self.register_buffer("action_bounds", actor.action_bounds.detach().clone())

    def forward(self, observations: Tensor) -> Tensor:
        """Return B tanh(mu) in action units, float32 (batch, action_count)."""
        return self.action_bounds * torch.tanh(self.mean_head(self.trunk(observations)))


def exportable_actor(actor: nn.Module) -> nn.Module:
    """Return the module the export scripts: the deterministic wrapper for a trained actor."""
    if isinstance(actor, SquashedGaussianActor):
        return DeterministicActor(actor).eval()
    return actor
