"""H1 cross-attention over frame tokens with a query per target."""

import math

import torch
from torch import Tensor, nn

from deep.s2.networks.config import LOG_SIGMA_RANGE, GuesserConfig
from deep.s2.networks.h1_parts import HeadOutputs, head_indices, mlp


class Attention(nn.Module):
    """Read F1, F2 and F3 frame tokens with one learned query per head."""

    def __init__(self, config: GuesserConfig) -> None:
        super().__init__()
        self.config = config
        width = config.attn_d
        self.rows: list[tuple[int, int]] = []
        for name in ("F1", "F2", "F3"):
            if name in config.slices:
                start, stop = config.slices[name]
                self.rows.extend(
                    (start + row_index * config.n_ch, start + (row_index + 1) * config.n_ch)
                    for row_index in range((stop - start) // config.n_ch)
                )
        self.count_slice = config.slices.get("count")
        has_history = "F1" in config.slices and "F2" in config.slices
        self.mask_slice = config.slices.get("mask") if has_history else None
        self.key, self.val = nn.Linear(config.n_ch, width), nn.Linear(config.n_ch, width)
        self.pos = nn.Parameter(torch.zeros(len(self.rows), width))
        head_count = len(config.kinds)
        self.q = nn.Parameter(torch.randn(head_count, width) / math.sqrt(width))
        self.guess_emb = nn.Parameter(torch.zeros(head_count, width))
        input_width = width + (1 if self.count_slice else 0)
        self.head = mlp((input_width, config.attn_head_hidden, 2), config.act)

    def _mask_history(self, logits: Tensor, features: Tensor) -> Tensor:
        if self.mask_slice is None:
            return logits
        mask_start, mask_stop = self.mask_slice
        history_is_real = features[:, mask_start:mask_stop] > 0.5
        # The mask covers F1 and F2. F3 tokens are always visible.
        is_real = torch.cat(
            [
                history_is_real,
                torch.ones(
                    history_is_real.shape[0],
                    len(self.rows) - history_is_real.shape[1],
                    dtype=torch.bool,
                    device=history_is_real.device,
                ),
            ],
            1,
        )
        return logits.masked_fill(~is_real.unsqueeze(1), float("-inf"))

    def forward(self, features: Tensor, actions: Tensor | None = None) -> HeadOutputs:
        """Return float standardised (sample, head) values and (sample, head, token) weights."""
        tokens = torch.stack([features[:, start:stop] for start, stop in self.rows], 1)
        keys, values = self.key(tokens) + self.pos, self.val(tokens) + self.pos
        logits = torch.einsum("kd,btd->bkt", self.q, keys) / math.sqrt(self.config.attn_d)
        weights = self._mask_history(logits, features).softmax(-1)
        readout = torch.einsum("bkt,btd->bkd", weights, values) + self.guess_emb
        if self.count_slice:
            count_start, count_stop = self.count_slice
            counts = (
                features[:, count_start:count_stop].unsqueeze(1).expand(-1, readout.shape[1], -1)
            )
            readout = torch.cat([readout, counts], -1)
        output = self.head(readout)
        gauss_indices = head_indices(self.config.kinds, "gauss")
        bern_indices = head_indices(self.config.kinds, "bern")
        return {
            "mu": output[:, gauss_indices, 0],
            "logsig": output[:, gauss_indices, 1].clamp(*LOG_SIGMA_RANGE),
            "logsig_raw": output[:, gauss_indices, 1],
            "logit": output[:, bern_indices, 0],
            "alpha": weights,
        }
