"""Build Stage 2 F2 rows with causal box averages over evaluator frames."""

from collections import deque

import numpy as np

from deep.s2.features.array_backend import ArrayBackend, FeatureArray
from deep.s2.features.config import FeatureConfig


def thin_filter(
    frames: FeatureArray, config: FeatureConfig, backend: ArrayBackend
) -> tuple[FeatureArray, FeatureArray]:
    """Return (..., tick_count, width) box averages and Boolean fill mask.

    Each age contributes 60 channels with the source frame's units.
    The optional final columns indicate which ages contain real frames.
    """
    prefix_shape = frames.shape[:-2] + (1, frames.shape[-1])
    prefix_sum = backend.concatenate(
        [backend.zeros_like_shape(prefix_shape, frames), backend.cumulative_sum(frames, -2)], -2
    )
    values, real_rows = [], []
    tick_indices = np.arange(frames.shape[-2])
    for age_ticks in config.thinned_ages_ticks():
        end = tick_indices - age_ticks
        start = np.maximum(end - config.thin_box + 1, 0)
        has_row = end >= 0
        end_exclusive = np.where(has_row, end + 1, 0)
        start = np.where(has_row, start, 0)
        frame_counts = np.where(has_row, end_exclusive - start, 1).astype(np.float64)[:, None]
        box = (
            backend.take_ticks(prefix_sum, end_exclusive) - backend.take_ticks(prefix_sum, start)
        ) / backend.constant_like(frame_counts, frames)
        has_row_weight = backend.constant_like(has_row.astype(np.float64)[:, None], frames)
        values.append(box * has_row_weight)
        real_rows.append(has_row_weight + 0 * frames[..., :1])
    channels = backend.concatenate(values)
    fill = backend.concatenate([row + 0 * frames for row in real_rows]) < 0.5
    if config.thin_mask:
        mask_channels = backend.concatenate(real_rows)
        channels = backend.concatenate([channels, mask_channels])
        fill = backend.concatenate([fill, backend.false_like(mask_channels)])
    return channels, fill


class ThinnedHistory:
    """Keep enough recent frames for each box average."""

    def __init__(self, config: FeatureConfig, depth: int) -> None:
        self._config = config
        self._ages_ticks = tuple(config.thinned_ages_ticks())
        self._frames: deque[np.ndarray] = deque(maxlen=depth)

    def step(self, frame: np.ndarray, tick_index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return float64 values and Boolean fill of shape (..., width)."""
        self._frames.append(frame)
        values, real_rows = [], []
        for age_ticks in self._ages_ticks:
            if age_ticks <= tick_index:
                oldest_age_ticks = min(age_ticks + self._config.thin_box - 1, tick_index)
                box = sum(
                    self._frames[-1 - index] for index in range(age_ticks, oldest_age_ticks + 1)
                ) / (oldest_age_ticks - age_ticks + 1)
                values.append(box)
                real_rows.append(1.0)
            else:
                values.append(0 * frame)
                real_rows.append(0.0)
        channels = np.concatenate(values, -1)
        fill = np.concatenate([np.full(frame.shape, weight < 0.5) for weight in real_rows], -1)
        if self._config.thin_mask:
            mask = np.concatenate(
                [np.full(frame.shape[:-1] + (1,), weight) for weight in real_rows], -1
            )
            channels = np.concatenate([channels, mask], -1)
            fill = np.concatenate([fill, np.zeros(mask.shape, bool)], -1)
        return channels, fill
