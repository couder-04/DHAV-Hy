"""Two-phase RMA models for DHAV-1W.

Phase 1 actor: privileged environment encoder ``mu(e_t) -> z`` plus base policy
``pi(current frame, z) -> action``.  The observation groups are ``actor``
(history of proprioception) and ``env_params`` (privileged ``e_t``); the actor
uses only the newest frame from the history, exactly as RMA's base policy uses
the current state.

Phase 2 adaptation module: ``phi(history) -> z_hat``.  This file contains both
so the Phase-1 checkpoint and the final deployed policy share one definition.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import MLP

_TERM_WIDTHS = (3, 3, 3, 16, 16, 16, 3)
_ONE_STEP = sum(_TERM_WIDTHS)


def _current_frame_indices(history_len: int) -> list[int]:
    idx: list[int] = []
    offset = 0
    for width in _TERM_WIDTHS:
        start = offset + (history_len - 1) * width
        idx.extend(range(start, start + width))
        offset += history_len * width
    return idx


def _frame_major_indices(history_len: int) -> list[int]:
    """Permutation from term-major-oldest-first to frame-major-oldest-first."""
    idx: list[int] = []
    for t in range(history_len):
        offset = 0
        for width in _TERM_WIDTHS:
            start = offset + t * width
            idx.extend(range(start, start + width))
            offset += history_len * width
    return idx


class RMAPrivilegedMLPModel(MLPModel):
    """Phase-1 actor: ``pi(current, mu(e_t))``."""

    def __init__(
        self,
        obs,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (512, 256, 128),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        latent_dim: int = 16,
    ) -> None:
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims=hidden_dims,
            activation=activation,
            obs_normalization=obs_normalization,
            distribution_cfg=distribution_cfg,
        )
        actor_dim = int(obs["actor"].shape[-1])
        e_dim = int(obs["env_params"].shape[-1])
        if actor_dim % _ONE_STEP != 0:
            raise ValueError(f"actor history {actor_dim} is not a multiple of {_ONE_STEP}")
        self.one_step = _ONE_STEP
        self.history_len = actor_dim // _ONE_STEP
        self.latent_dim = int(latent_dim)
        self.e_dim = e_dim
        self.register_buffer(
            "current_frame_idx",
            torch.tensor(_current_frame_indices(self.history_len), dtype=torch.long),
            persistent=False,
        )
        self.mu = nn.Sequential(
            nn.Linear(e_dim, 64),
            nn.ELU(),
            nn.Linear(64, 64),
            nn.ELU(),
            nn.Linear(64, self.latent_dim),
            nn.Tanh(),
        )
        out = (
            self.distribution.input_dim
            if self.distribution is not None
            else output_dim
        )
        self.mlp = MLP(
            self.one_step + self.latent_dim,
            out,
            hidden_dims,
            activation,
        )
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.mlp)

    def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
        history = obs["actor"]
        e = obs["env_params"]
        z = self.mu(e)
        current = history[:, self.current_frame_idx]
        return torch.cat([current, z], dim=-1)

    def policy_with_z(
        self, history: torch.Tensor, z: torch.Tensor, stochastic_output: bool = False
    ) -> torch.Tensor:
        current = history[:, self.current_frame_idx]
        mlp_output = self.mlp(torch.cat([current, z], dim=-1))
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mlp_output)
                return self.distribution.sample()
            return self.distribution.deterministic_output(mlp_output)
        return mlp_output

    def mu_forward(self, e: torch.Tensor) -> torch.Tensor:
        return self.mu(e)


class RMA2AdaptationModule(nn.Module):
    """Phase-2 ``phi(history) -> z_hat`` with a 1-D temporal encoder.

    The env history is term-major oldest-first.  It is first permuted to
    frame-major [B, H, 60], then a small 1-D CNN captures contact/slip/phase
    structure across time.
    """

    def __init__(
        self,
        history_len: int,
        latent_dim: int = 16,
        one_step: int = _ONE_STEP,
    ) -> None:
        super().__init__()
        self.history_len = int(history_len)
        self.one_step = int(one_step)
        self.latent_dim = int(latent_dim)
        self.register_buffer(
            "frame_idx",
            torch.tensor(_frame_major_indices(self.history_len), dtype=torch.long),
            persistent=False,
        )
        self.conv = nn.Sequential(
            nn.Conv1d(self.one_step, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, self.history_len, self.one_step)
            flat = self.conv(dummy.transpose(1, 2)).flatten(1).shape[1]
        self.head = nn.Sequential(
            nn.Linear(flat, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, self.latent_dim),
            nn.Tanh(),
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        frames = history[:, self.frame_idx].reshape(
            history.shape[0], self.history_len, self.one_step
        )
        x = self.conv(frames.transpose(1, 2)).flatten(1)
        return self.head(x)
