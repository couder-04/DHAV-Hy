"""RMA6 Phase-2 phi(25x76) -> z16."""
from __future__ import annotations
import torch
import torch.nn as nn

_TERM_WIDTHS = (3, 3, 3, 16, 16, 16, 3, 16)
_ONE_STEP = sum(_TERM_WIDTHS)


def _frame_major_indices(history_len: int) -> list[int]:
    idx = []
    for t in range(history_len):
        off = 0
        for w in _TERM_WIDTHS:
            start = off + t * w
            idx.extend(range(start, start + w))
            off += history_len * w
    return idx


class RMA6AdaptationModule(nn.Module):
    def __init__(self, history_len: int, latent_dim: int = 16,
                 one_step: int = _ONE_STEP):
        super().__init__()
        self.history_len = int(history_len)
        self.one_step = int(one_step)
        self.latent_dim = int(latent_dim)
        self.register_buffer("frame_idx",
                             torch.tensor(_frame_major_indices(self.history_len),
                                          dtype=torch.long), persistent=False)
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
            nn.Linear(flat, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, self.latent_dim), nn.Tanh(),
        )

    def forward(self, history):
        frames = history[:, self.frame_idx].reshape(
            history.shape[0], self.history_len, self.one_step)
        x = self.conv(frames.transpose(1, 2)).flatten(1)
        return self.head(x)
