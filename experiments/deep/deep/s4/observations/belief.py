"""Run a trained S2 network inside the environment step to produce the actor's belief (M1.5).

The S2 network reads the S1 channels of every tick and keeps its own streaming memory, as it
will inside the exported TorchScript (D56). Its weights are frozen during S4 training.
"""

from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor, nn


class StreamingBelief(Protocol):
    """What S4 needs from an S2 network: per-environment reset and one tick at a time."""

    def reset_envs(self, env_mask: Tensor) -> None:
        """Clear the streaming memory of the environments in the bool (num_envs,) mask."""
        ...

    def __call__(self, channels: Tensor) -> Tensor:
        """Map float (num_envs, channel_count) S1 channels to (num_envs, belief_size)."""
        ...


def load_belief_network(checkpoint_path: Path) -> nn.Module:
    """Load a TorchScript S2 belief network from ``checkpoint_path`` (frozen, eval mode)."""
    network = torch.jit.load(str(checkpoint_path), map_location="cpu")
    network.eval()
    for parameter in network.parameters():
        parameter.requires_grad_(False)
    return network


class BeliefStage(nn.Module):
    """Wrap a streaming S2 network: check the belief size, never pass gradients back."""

    def __init__(self, network: StreamingBelief, belief_size: int) -> None:
        super().__init__()
        self.network = network
        self.belief_size = belief_size

    def reset_envs(self, env_mask: Tensor) -> None:
        """Forward a per-environment reset to the S2 network."""
        self.network.reset_envs(env_mask)

    @torch.no_grad()
    def forward(self, channels: Tensor) -> Tensor:
        """Return float32 (num_envs, belief_size) belief for one tick of S1 channels."""
        belief = self.network(channels)
        if belief.shape != (channels.shape[0], self.belief_size):
            raise ValueError(
                f"S2 belief shape {tuple(belief.shape)}, expected size {self.belief_size}"
            )
        return belief.float()
