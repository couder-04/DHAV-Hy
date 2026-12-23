"""HIM Estimator module for the Hybrid Internal Model (HIM) architecture.

Estimates base linear velocity (3 dims) and an environmental latent representation
z (16 dims, L2-normalized) from historical proprioceptive observation sequences.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HIMEstimator(nn.Module):
    """Hybrid Internal Model (HIM) State and Latent Estimator.

    Takes historical observation sequences (360 dims: 6 frames x 60 dims in
    term_major_oldest_first layout) and infers:
    1. Base linear velocity [vx, vy, vz] (3 dims)
    2. Latent dynamics representation z (16 dims, L2-normalized)

    Architecture:
        [360 -> 256 -> 128 -> 19], using ELU activations.
    Output:
        Tensor of shape [batch_size, 19] with z L2-normalized.
    """

    def __init__(
        self,
        input_dim: int = 360,
        hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        output_dim: int = 19,
        vel_dim: int = 3,
        latent_dim: int = 16,
        activation: str = "elu",
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.vel_dim = vel_dim
        self.latent_dim = latent_dim
        assert self.vel_dim + self.latent_dim == output_dim, (
            f"vel_dim ({vel_dim}) + latent_dim ({latent_dim}) must equal output_dim ({output_dim})"
        )

        act_cls = getattr(nn, activation.upper(), nn.ELU)

        layers: list[nn.Module] = []
        curr_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(curr_dim, h_dim))
            layers.append(act_cls())
            curr_dim = h_dim
        layers.append(nn.Linear(curr_dim, output_dim))

        self.mlp = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self) -> None:
        """Orthogonal weight initialization for stable RL dynamics."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.414)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, obs_history: torch.Tensor) -> torch.Tensor:
        """Forward pass of the estimator.

        Args:
            obs_history: Tensor of shape [batch_size, 360].

        Returns:
            Tensor of shape [batch_size, 19]:
                - [:3]: estimated linear velocity (vx, vy, vz)
                - [3:]: L2-normalized latent vector z
        """
        raw = self.mlp(obs_history)
        vel = raw[..., :self.vel_dim]
        raw_z = raw[..., self.vel_dim:]
        z = F.normalize(raw_z, p=2, dim=-1, eps=1e-8)
        return torch.cat([vel, z], dim=-1)

    def estimate_velocity(self, obs_history: torch.Tensor) -> torch.Tensor:
        """Convenience method returning only the 3-D velocity prediction."""
        return self.forward(obs_history)[..., :self.vel_dim]

    def estimate_latent(self, obs_history: torch.Tensor) -> torch.Tensor:
        """Convenience method returning only the 16-D normalized latent vector z."""
        return self.forward(obs_history)[..., self.vel_dim:]
