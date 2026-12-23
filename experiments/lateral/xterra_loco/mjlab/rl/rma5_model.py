"""RMA5 Phase-1 actor: 76-d current frame + privileged z."""
from __future__ import annotations
import torch
import torch.nn as nn
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import MLP

_TERM_WIDTHS = (3, 3, 3, 16, 16, 16, 3, 8, 8)
_ONE_STEP = sum(_TERM_WIDTHS)


def _current_frame_indices(history_len: int) -> list[int]:
    idx: list[int] = []
    off = 0
    for w in _TERM_WIDTHS:
        start = off + (history_len - 1) * w
        idx.extend(range(start, start + w))
        off += history_len * w
    return idx


class RMA5PrivilegedMLPModel(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim,
                 hidden_dims=(512, 256, 128), activation="elu",
                 obs_normalization=False, distribution_cfg=None,
                 latent_dim=16):
        super().__init__(obs, obs_groups, obs_set, output_dim,
                         hidden_dims=hidden_dims, activation=activation,
                         obs_normalization=obs_normalization,
                         distribution_cfg=distribution_cfg)
        actor_dim = int(obs["actor"].shape[-1])
        if actor_dim % _ONE_STEP != 0:
            raise ValueError(f"actor history {actor_dim} is not a multiple of {_ONE_STEP}")
        self.one_step = _ONE_STEP
        self.history_len = actor_dim // _ONE_STEP
        self.latent_dim = int(latent_dim)
        self.e_dim = int(obs["env_params"].shape[-1])
        self.register_buffer("current_frame_idx",
                             torch.tensor(_current_frame_indices(self.history_len),
                                          dtype=torch.long), persistent=False)
        self.mu = nn.Sequential(
            nn.Linear(self.e_dim, 64), nn.ELU(),
            nn.Linear(64, 64), nn.ELU(),
            nn.Linear(64, self.latent_dim), nn.Tanh(),
        )
        out = self.distribution.input_dim if self.distribution is not None else output_dim
        self.mlp = MLP(self.one_step + self.latent_dim, out, hidden_dims, activation)
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.mlp)

    def get_latent(self, obs, masks=None, hidden_state=None):
        z = self.mu(obs["env_params"])
        current = obs["actor"][:, self.current_frame_idx]
        return torch.cat([current, z], dim=-1)

    def policy_with_z(self, history, z, stochastic_output=False):
        current = history[:, self.current_frame_idx]
        mlp_output = self.mlp(torch.cat([current, z], dim=-1))
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(mlp_output)
                return self.distribution.sample()
            return self.distribution.deterministic_output(mlp_output)
        return mlp_output

    def mu_forward(self, e):
        return self.mu(e)
