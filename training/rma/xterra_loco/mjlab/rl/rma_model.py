"""RMA-style history-adaptation actor for the DHAV-1W velocity task.

Implements the deployable half of RMA (Kumar et al., 2021) in the RSL-RL model
API: a history encoder ``phi`` compresses the 360-d term-major actor history
into a latent ``z`` (16-d), and the base policy ``pi`` consumes the CURRENT
60-d frame plus ``z``.  The privileged critic is unchanged (414-d), so the
asymmetric actor/critic split of RMA is preserved.

This is the single-stage adaptation variant: ``phi`` is trained end-to-end with
PPO against the task return.  The paper's Phase-2 supervised regression of
``phi`` onto a privileged environment-factor embedding requires a second
training phase and is noted as future work.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import MLP

# Term widths of one 60-d actor frame, in the deploy term-major order.
_TERM_WIDTHS = (3, 3, 3, 16, 16, 16, 3)
_ONE_STEP = sum(_TERM_WIDTHS)


def _current_frame_indices(history_len: int) -> list[int]:
    """Indices of the NEWEST frame in a term-major oldest-first history."""
    idx: list[int] = []
    offset = 0
    for width in _TERM_WIDTHS:
        start = offset + (history_len - 1) * width
        idx.extend(range(start, start + width))
        offset += history_len * width
    return idx


class RMAHistoryMLPModel(MLPModel):
    """MLP actor whose input is ``[current frame, z]`` with ``z = phi(history)``."""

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
        if self.obs_dim % _ONE_STEP != 0:
            raise ValueError(
                f"RMAHistoryMLPModel expects a multiple of {_ONE_STEP} actor obs, "
                f"got {self.obs_dim}"
            )
        self.one_step = _ONE_STEP
        self.history_len = self.obs_dim // _ONE_STEP
        self.latent_dim = int(latent_dim)
        self.register_buffer(
            "current_frame_idx",
            torch.tensor(_current_frame_indices(self.history_len), dtype=torch.long),
            persistent=False,
        )
        self.history_encoder = nn.Sequential(
            nn.Linear(self.obs_dim, 128),
            nn.ELU(),
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, self.latent_dim),
            nn.Tanh(),
        )
        out_dim = (
            self.distribution.input_dim
            if self.distribution is not None
            else output_dim
        )
        self._rebuild_head(out_dim, hidden_dims, activation)

    def _rebuild_head(self, out_dim: int, hidden_dims, activation) -> None:
        self.mlp = MLP(
            self.one_step + self.latent_dim,
            out_dim,
            hidden_dims,
            activation,
        )
        if self.distribution is not None:
            self.distribution.init_mlp_weights(self.mlp)

    def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
        history = super().get_latent(obs, masks, hidden_state)
        z = self.history_encoder(history)
        current = history[:, self.current_frame_idx]
        return torch.cat([current, z], dim=-1)
