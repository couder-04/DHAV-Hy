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
        self.mean_head_in_action_units: bool = actor.mean_head_in_action_units
        self.register_buffer("action_bounds", actor.action_bounds.detach().clone())
        self.register_buffer("input_scale", actor.input_scale.detach().clone())

    def forward(self, observations: Tensor) -> Tensor:
        """Return B tanh(mu) in action units, float32 (batch, action_count)."""
        scaled = observations * self.input_scale
        mean = self.mean_head(self.trunk(scaled))
        if self.mean_head_in_action_units:
            mean = mean / self.action_bounds
        return self.action_bounds * torch.tanh(mean)


def exportable_actor(actor: nn.Module) -> nn.Module:
    """Return the module the export scripts: the deterministic wrapper for a trained actor."""
    if isinstance(actor, SquashedGaussianActor):
        return DeterministicActor(actor).eval()
    return actor
