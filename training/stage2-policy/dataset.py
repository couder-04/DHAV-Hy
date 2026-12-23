"""Dataset and DataLoader utilities for Stage 2 Guesser training and evaluation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

import sys
RL_ROOT = Path(__file__).resolve().parent.parent
if str(RL_ROOT) not in sys.path:
    sys.path.insert(0, str(RL_ROOT))

from stage2.constants import (
    ONE_STEP_OBS_DIM,
    NUM_TARGETS,
    DEFAULT_MAX_HISTORY,
)
from stage2.models import convert_history_layout


class GuesserDataset(Dataset):
    """PyTorch Dataset for supervised learning of Stage 2 Guesser.

    Can load from:
      1. Pre-saved .npz or .pt files.
      2. In-memory numpy or torch arrays of histories and targets.
      3. Raw episodic trajectories, extracting sliding history windows.
    """

    def __init__(
        self,
        histories: np.ndarray | torch.Tensor | None = None,
        targets: np.ndarray | torch.Tensor | None = None,
        file_path: str | Path | None = None,
        history_len: int = DEFAULT_MAX_HISTORY,
        layout: str = "step_major",
        obs_dim: int = ONE_STEP_OBS_DIM,
    ):
        super().__init__()
        self.history_len = history_len
        self.layout = layout
        self.obs_dim = obs_dim

        if file_path is not None:
            self._load_from_file(file_path)
        elif histories is not None and targets is not None:
            self._init_from_arrays(histories, targets)
        else:
            raise ValueError("Must provide either file_path or both histories and targets.")

    def _init_from_arrays(self, histories, targets):
        if isinstance(histories, np.ndarray):
            histories = torch.from_numpy(histories).float()
        else:
            histories = histories.float()

        if isinstance(targets, np.ndarray):
            targets = torch.from_numpy(targets).float()
        else:
            targets = targets.float()

        # Ensure histories shape is (N, T, D) canonical step-major 3D
        if histories.dim() == 2:
            n_samples, total_dim = histories.shape
            if total_dim % self.obs_dim != 0:
                raise ValueError(f"Dim {total_dim} not divisible by obs_dim {self.obs_dim}")
            t_steps = total_dim // self.obs_dim
            histories_3d = histories.view(n_samples, t_steps, self.obs_dim)
        elif histories.dim() == 3:
            # Check if (N, T, D) or (N, D, T)
            if histories.shape[2] == self.obs_dim:
                histories_3d = histories
            elif histories.shape[1] == self.obs_dim:
                histories_3d = histories.transpose(1, 2)
            else:
                raise ValueError(f"Neither dim 1 nor 2 matches obs_dim {self.obs_dim}")
        else:
            raise ValueError(f"Unsupported history rank: {histories.dim()}")

        # Slice to requested history length if sequence is longer
        cur_t = histories_3d.shape[1]
        if cur_t >= self.history_len:
            histories_3d = histories_3d[:, -self.history_len:, :]
        else:
            # Pad front if sequence is shorter
            pad = histories_3d[:, :1, :].repeat(1, self.history_len - cur_t, 1)
            histories_3d = torch.cat([pad, histories_3d], dim=1)

        # Convert to target layout
        if self.layout == "term_major":
            # (N, D, T)
            self.histories = histories_3d.transpose(1, 2).contiguous()
        else:
            # (N, T, D)
            self.histories = histories_3d.contiguous()

        self.targets = targets.contiguous()
        assert len(self.histories) == len(self.targets), "Mismatched dataset lengths"

    def _load_from_file(self, file_path: str | Path):
        path = Path(file_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        if path.suffix == ".npz":
            data = np.load(path)
            # Find history and target keys
            h_key = next((k for k in ["histories", "history", "obs_history", "obs", "x"] if k in data), None)
            t_key = next((k for k in ["targets", "target", "labels", "y", "gt"] if k in data), None)

            if h_key is None or t_key is None:
                raise KeyError(f"Could not find history/target keys in {data.files}")

            raw_hist = data[h_key]
            raw_targ = data[t_key]
            self._init_from_arrays(raw_hist, raw_targ)

        elif path.suffix in (".pt", ".pth"):
            data = torch.load(path, map_location="cpu")
            if isinstance(data, dict):
                h_key = next((k for k in ["histories", "history", "obs_history", "obs", "x"] if k in data), None)
                t_key = next((k for k in ["targets", "target", "labels", "y", "gt"] if k in data), None)
                if h_key is None or t_key is None:
                    raise KeyError(f"Could not find history/target keys in dict keys: {data.keys()}")
                raw_hist = data[h_key]
                raw_targ = data[t_key]
            elif isinstance(data, (tuple, list)) and len(data) == 2:
                raw_hist, raw_targ = data
            else:
                raise ValueError(f"Unrecognized torch data structure in {path}")
            self._init_from_arrays(raw_hist, raw_targ)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.histories[idx], self.targets[idx]


def build_sliding_history_dataset(
    episodes_obs: Sequence[np.ndarray],
    episodes_targets: Sequence[np.ndarray],
    history_len: int = DEFAULT_MAX_HISTORY,
    layout: str = "step_major",
) -> GuesserDataset:
    """Builds sliding history windows from episodic rollouts.

    Args:
        episodes_obs: List of (T_ep, 60) observation arrays.
        episodes_targets: List of (T_ep, 18) target arrays.
        history_len: Length of sliding window.
        layout: 'step_major' or 'term_major'.

    Returns:
        GuesserDataset instance with (N, history_len, 60) windows and corresponding (N, 18) targets.
    """
    all_hist = []
    all_targ = []

    for obs, targ in zip(episodes_obs, episodes_targets):
        ep_len = len(obs)
        if ep_len == 0:
            continue
        # Pad beginning of episode by repeating first frame
        pad = np.repeat(obs[:1], history_len - 1, axis=0)
        padded_obs = np.concatenate([pad, obs], axis=0)  # (ep_len + H - 1, 60)

        # Extract sliding windows
        for t in range(ep_len):
            window = padded_obs[t : t + history_len]  # (history_len, 60)
            all_hist.append(window)
            all_targ.append(targ[t])

    histories_np = np.stack(all_hist, axis=0).astype(np.float32)
    targets_np = np.stack(all_targ, axis=0).astype(np.float32)
    return GuesserDataset(histories=histories_np, targets=targets_np, history_len=history_len, layout=layout)


def create_dataloaders(
    dataset: GuesserDataset | str | Path,
    batch_size: int = 256,
    val_ratio: float = 0.2,
    shuffle: bool = True,
    seed: int = 42,
    num_workers: int = 0,
    history_len: int = DEFAULT_MAX_HISTORY,
    layout: str = "step_major",
) -> tuple[DataLoader, DataLoader]:
    """Splits dataset into train and validation sets, returning DataLoaders."""
    if isinstance(dataset, (str, Path)):
        dataset = GuesserDataset(file_path=dataset, history_len=history_len, layout=layout)

    n_total = len(dataset)
    n_val = int(n_total * val_ratio)
    n_train = n_total - n_val

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = torch.utils.data.random_split(dataset, [n_train, n_val], generator=generator)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    return train_loader, val_loader
