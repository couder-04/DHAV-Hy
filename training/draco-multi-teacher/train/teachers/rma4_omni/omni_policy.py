"""Self-contained EnvSuite policy loader for the final RMA-history checkpoint.

EnvSuite supplies a 25 x 60 term-major-oldest-first history because the adjacent
`deploy.yaml` declares history_size: 25. This adapter reconstructs the RMA2
history CNN and the 76 -> 512 -> 256 -> 128 -> 16 actor without importing mjlab
or rsl_rl at evaluation time.

Place the trained final.pt next to this file (submission/final.pt), or set
DRACO_OMNI_CHECKPOINT to another checkpoint path.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

TERM_DIMS = (3, 3, 3, 16, 16, 16, 3)
ONE_STEP = sum(TERM_DIMS)


def _current_frame_indices(history_len: int) -> list[int]:
    out: list[int] = []
    offset = 0
    for width in TERM_DIMS:
        start = offset + (history_len - 1) * width
        out.extend(range(start, start + width))
        offset += history_len * width
    return out


def _frame_major_indices(history_len: int) -> list[int]:
    out: list[int] = []
    for t in range(history_len):
        offset = 0
        for width in TERM_DIMS:
            out.extend(range(offset + t * width, offset + (t + 1) * width))
            offset += history_len * width
    return out


class HistoryEncoder(nn.Module):
    def __init__(self, history_len: int, latent_dim: int):
        super().__init__()
        self.history_len = int(history_len)
        self.frame_idx = torch.tensor(_frame_major_indices(history_len), dtype=torch.long)
        self.conv = nn.Sequential(
            nn.Conv1d(ONE_STEP, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, history_len, ONE_STEP)
            flat = self.conv(dummy.transpose(1, 2)).flatten(1).shape[1]
        self.head = nn.Sequential(
            nn.Linear(flat, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
            nn.Tanh(),
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        b = history.shape[0]
        frames = history[:, self.frame_idx.to(history.device)].reshape(
            b, self.history_len, ONE_STEP
        )
        return self.head(self.conv(frames.transpose(1, 2)).flatten(1))


class OmniPolicy:
    def __init__(self, checkpoint: str | None = None):
        torch.set_num_threads(1)
        ckpt_path = Path(
            checkpoint
            or os.environ.get("DRACO_OMNI_CHECKPOINT", Path(__file__).with_name("final.pt"))
        ).expanduser()
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"DRACO-OMNI checkpoint not found: {ckpt_path}. Train/export final.pt first "
                "or set DRACO_OMNI_CHECKPOINT."
            )
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if "phi_state_dict" not in ck or "actor_state_dict" not in ck:
            raise ValueError("Expected a two-phase RMA checkpoint with actor_state_dict + phi_state_dict")

        self.history_len = int(ck.get("history_size", 25))
        self.latent_dim = int(ck.get("latent_dim", 16))
        if self.history_len <= 1:
            raise ValueError(f"Expected history_size > 1, got {self.history_len}")

        sd = ck["actor_state_dict"]
        self.actor = nn.Sequential(
            nn.Linear(ONE_STEP + self.latent_dim, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 16),
        )
        actor_state = {
            k.removeprefix("mlp."): v
            for k, v in sd.items()
            if k.startswith("mlp.")
        }
        self.actor.load_state_dict(actor_state, strict=True)

        self.phi = HistoryEncoder(self.history_len, self.latent_dim)
        self.phi.load_state_dict(ck["phi_state_dict"], strict=True)
        self.current_idx = torch.tensor(_current_frame_indices(self.history_len), dtype=torch.long)
        self.actor.eval()
        self.phi.eval()
        self.name = f"DRACO-OMNI ({ckpt_path.name})"

    def reset(self, seed: int = 0):
        # EnvSuite owns the rolling observation history and resets it per episode.
        del seed

    @torch.inference_mode()
    def act(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32)).reshape(1, -1)
        expected = self.history_len * ONE_STEP
        if x.shape[-1] != expected:
            raise ValueError(
                f"EnvSuite supplied {x.shape[-1]} observations; checkpoint requires "
                f"{self.history_len} x {ONE_STEP} = {expected}. Check adjacent deploy.yaml."
            )
        z = self.phi(x)
        current = x[:, self.current_idx]
        action = self.actor(torch.cat((current, z), dim=-1))
        if not torch.isfinite(action).all():
            raise FloatingPointError("DRACO-OMNI produced a non-finite action")
        return action.reshape(-1).cpu().numpy().astype(np.float64)


def make_policy():
    return OmniPolicy()
