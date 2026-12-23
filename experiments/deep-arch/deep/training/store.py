"""One set's episodes as flat rows plus an index, on the compute device or in host RAM."""

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class StoreRows:
    """The host data of one set.

    episodes: episode ids; inputs (rows + 1, channels) and labels (rows + 1, guesses) float32,
    the last row the pad row; supervised: per episode (ticks,) bool; lengths: ticks per episode;
    meta: per episode key, epi, tick, t, events.
    """

    episodes: list[int]
    inputs: np.ndarray
    labels: np.ndarray
    supervised: list[np.ndarray]
    lengths: list[int]
    meta: list[dict[str, Any]]


class Store:
    """One set's episodes as flat rows plus an index.

    x (N + 1, C) and y (N + 1, K) float32; the last row is the pad row (x = channel mean, so 0 after
    normalisation; y = NaN, so never a label). resident: the rows live on the compute device
    (train, val_fit: what training reads); else in host RAM, moved chunk by chunk when scored (test
    plan 20.1 #4); a non-resident store keeps no device labels. The attribute names are read by the
    trainer and the tests.
    """

    cnt_g: np.ndarray
    cnt_b: np.ndarray
    n_sup: np.ndarray

    def __init__(
        self, rows: StoreRows, device: object, *, is_resident: bool = True, is_mapped: bool = False
    ) -> None:
        import torch  # noqa: PLC0415 - torch loads with the trainer

        self.eps, self.lens = list(rows.episodes), np.asarray(rows.lengths, np.int64)
        self.off = np.r_[0, np.cumsum(self.lens)].astype(np.int64)
        self.pad_row = int(self.off[-1])
        self.meta = rows.meta  # per episode: key, epi, tick, t, events
        self.Y_host, self.sup = rows.labels, rows.supervised  # NaN off the supervised rows
        self.device = torch.device(device)
        home = self.device if is_resident and not is_mapped else torch.device("cpu")
        self.x = torch.as_tensor(rows.inputs).to(home)
        self.y = torch.as_tensor(rows.labels).to(home) if is_resident else None
        self.off_t = torch.as_tensor(self.off).to(home)  # the index lives where the rows live
        self.lens_t = torch.as_tensor(self.lens).to(home)
        self.loss_weight = None
        if any("loss_weight" in record for record in self.meta):
            weights = np.concatenate(
                [*(record["loss_weight"] for record in self.meta), np.ones(1, np.float32)]
            )
            self.loss_weight = torch.as_tensor(weights).to(home)

    def __len__(self) -> int:
        """Return the number of episodes."""
        return len(self.eps)

    @cached_property
    def tick_periods_s(self) -> "torch.Tensor":
        """Return float32 recorded intervals (rows + 1,) in seconds, with zero padding."""
        import torch  # noqa: PLC0415 - torch loads with the trainer

        from deep.training.tick_periods import episode_periods_s  # noqa: PLC0415

        periods_s = np.concatenate(
            [*(episode_periods_s(record) for record in self.meta), np.zeros(1, np.float32)]
        )
        return torch.as_tensor(periods_s, device=self.x.device)

    @cached_property
    def driver_ids(self) -> "torch.Tensor":
        """Return dense int64 training driver indices (episode,) on the store device."""
        import torch  # noqa: PLC0415 - torch loads with the trainer

        from deep.training.driver_targets import driver_classes, driver_targets  # noqa: PLC0415

        classes = driver_classes(self.meta)
        values = driver_targets(self.meta, np.arange(len(self)), classes)
        return torch.as_tensor(values, device=self.x.device)

    def gather(
        self, members: "np.ndarray | torch.Tensor", length: int
    ) -> tuple["torch.Tensor", "torch.Tensor | None"]:
        """Return the rows of episodes members, padded to length with the pad row, on the device.

        x (episodes, length, C), y (episodes, length, K) or None. members is a host array, or an
        index tensor where the rows live: with a resident store and an index tensor on the device
        nothing is copied from the host.
        """
        row_index = self.batch_rows(members, length)
        return self.take_rows(row_index)

    def batch_rows(self, members: "np.ndarray | torch.Tensor", length: int) -> "torch.Tensor":
        """Return padded episode row indices on the storage device."""
        import torch  # noqa: PLC0415

        index = (
            members if torch.is_tensor(members) else torch.as_tensor(np.asarray(members, np.int64))
        )
        index = index.to(self.x.device)
        positions = torch.arange(length, device=self.x.device)
        return torch.where(
            positions.view(1, -1) < self.lens_t[index].view(-1, 1),
            self.off_t[index].view(-1, 1) + positions.view(1, -1),
            self.pad_row,
        )

    def take_rows(self, row_index: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor | None"]:
        """Gather real or padded rows and move the result to the compute device."""
        inputs, labels = self.x[row_index], (None if self.y is None else self.y[row_index])
        if self.x.device != self.device:
            inputs = inputs.to(self.device)
            labels = None if labels is None else labels.to(self.device)
        return inputs, labels
