"""Build causal peaks, counts, and ages for slip and saturation events."""

import numpy as np

from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.s2.features.array_backend import ArrayBackend, FeatureArray, shift_ticks
from deep.s2.features.config import EVENT_NAMES, FeatureConfig
from deep.s2.features.physics import FrameParts


def _event_batch(
    is_active: FeatureArray,
    magnitude: FeatureArray,
    peak_keep: float,
    backend: ArrayBackend,
) -> list[FeatureArray]:
    tick_indices = backend.float_range(is_active.shape[-1], magnitude) + 0 * magnitude
    if peak_keep == 1.0:
        peak = backend.cumulative_max(magnitude, -1)
    else:
        # Compute the decayed maximum in log space to avoid overflow.
        log_keep = np.log(peak_keep)
        peak = backend.exponential(
            tick_indices * log_keep
            + backend.cumulative_max(
                backend.natural_log(backend.maximum(magnitude, 1e-300)) - tick_indices * log_keep,
                -1,
            )
        )
        peak = backend.where(peak <= 1e-290, 0.0, peak)
    active_weight = backend.to_float(is_active)
    count = backend.cumulative_sum(active_weight * (1 - shift_ticks(active_weight, 1, backend)), -1)
    last_tick = backend.cumulative_max(backend.where(is_active, tick_indices, -1.0), -1)
    since_s = backend.where(
        last_tick >= 0,
        (tick_indices - last_tick) * FRAME_PERIOD_S,
        (tick_indices + 1) * FRAME_PERIOD_S,
    )
    return [peak, count, since_s]


def event_features(parts: FrameParts, config: FeatureConfig, backend: ArrayBackend) -> FeatureArray:
    """Return (..., tick_count, 6) channels in backend dtype.

    Each event has peak magnitude (m/s for slip, ratio for saturation),
    event count, and time since the most recent active tick (s).
    """
    columns = []
    for name in EVENT_NAMES:
        columns.extend(
            _event_batch(
                parts.event_states[name], parts.event_magnitudes[name], config.peak_keep, backend
            )
        )
    return backend.stack(columns, -1)


class EventHistory:
    """Track one event type's peak, count, and last active tick."""

    def __init__(self, peak_keep: float) -> None:
        self._peak_keep = peak_keep
        self._peak: FeatureArray = 0.0
        self._count: FeatureArray = 0.0
        self._last_tick: FeatureArray = -1.0
        self._previous_weight: FeatureArray = 0.0

    def step(
        self, is_active: np.ndarray, magnitude: np.ndarray, tick_index: int
    ) -> list[FeatureArray]:
        """Return float64 peak, count, and age (s) arrays of shape (...,)."""
        self._peak = np.maximum(self._peak_keep * self._peak, magnitude)
        active_weight = is_active.astype(np.float64)
        self._count = self._count + active_weight * (1 - self._previous_weight)
        self._previous_weight = active_weight
        self._last_tick = np.where(is_active, float(tick_index), self._last_tick)
        # Before the first event, measure from one tick before the episode.
        since_s = np.where(
            self._last_tick >= 0,
            (tick_index - self._last_tick) * FRAME_PERIOD_S,
            (tick_index + 1) * FRAME_PERIOD_S,
        )
        return [self._peak + 0 * magnitude, self._count + 0 * magnitude, since_s + 0 * magnitude]
