"""Pad several stitched sequences into one (sequence, tick) batch for the GPU.

Padding sits only at the END of each sequence and points at the store's pad row (channel-mean
inputs, NaN labels): padded ticks add nothing to the loss and come after every real tick, so they
cannot change any state a real tick reads. Chunks are fixed tick windows shared by the whole batch.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.training.speed_options import to_device
from deep.training.stitched_sequence import SequenceRows
from deep.training.store import Store

if TYPE_CHECKING:
    import torch

NO_EPISODE = -1


@dataclass(frozen=True)
class PaddedSequences:
    """Device tensors of one padded batch.

    row_index (sequence, tick) int64 store rows (pad row after the end); elapsed_s (sequence, tick)
    float32 seconds since the sequence start (continued past the end at the nominal period);
    episode_index (sequence, tick) int64 store episode, NO_EPISODE on padding; lengths (sequence,).
    """

    row_index: "torch.Tensor"
    elapsed_s: "torch.Tensor"
    episode_index: "torch.Tensor"
    lengths: np.ndarray

    @property
    def tick_count(self) -> int:
        """Return the padded length in ticks."""
        return int(self.row_index.shape[1])


def pad_sequences(
    sequences: list[SequenceRows], store: Store, *, is_async: bool = False
) -> PaddedSequences:
    """Return the padded batch of the given sequences on the store's row device.

    is_async (train.async_index_copies): pinned, non-blocking copies; the same values.
    """
    import torch  # noqa: PLC0415 - torch loads with the trainer

    lengths = np.array([len(rows.row_indices) for rows in sequences], np.int64)
    tick_count = int(lengths.max())
    row_index = np.full((len(sequences), tick_count), store.pad_row, np.int64)
    elapsed_s = np.zeros((len(sequences), tick_count), np.float64)
    episode_index = np.full((len(sequences), tick_count), NO_EPISODE, np.int64)
    for position, rows in enumerate(sequences):
        length = lengths[position]
        row_index[position, :length] = rows.row_indices
        elapsed_s[position, :length] = rows.sequence_time_s
        episode_index[position, :length] = rows.episode_indices
        extra_ticks = np.arange(1, tick_count - length + 1)
        elapsed_s[position, length:] = rows.sequence_time_s[-1] + extra_ticks * FRAME_PERIOD_S
    device = store.x.device
    return PaddedSequences(
        to_device(row_index, device, is_async=is_async),
        to_device(elapsed_s, device, torch.float32, is_async=is_async),
        to_device(episode_index, device, is_async=is_async),
        lengths,
    )


def chunk_slices(tick_count: int, chunk_s: float) -> list[slice]:
    """Return consecutive tick windows of chunk_s seconds at the nominal 50 Hz period."""
    chunk_ticks = max(1, round(chunk_s / FRAME_PERIOD_S))
    return [
        slice(start, min(start + chunk_ticks, tick_count))
        for start in range(0, tick_count, chunk_ticks)
    ]
