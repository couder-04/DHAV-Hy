"""Build information-form evidence stores from gated per-frame readings."""

import numpy as np

from deep.s2.features.array_backend import ArrayBackend, FeatureArray, shift_ticks
from deep.s2.features.config import EVIDENCE_STORE_NAMES, FeatureConfig
from deep.s2.features.physics import FrameParts


def _event_reading_sum(
    gates: FeatureArray,
    readings: FeatureArray,
    rising: FeatureArray,
    count: FeatureArray,
    backend: ArrayBackend,
) -> FeatureArray:
    tick_indices = backend.integer_range(gates.shape[-1], gates) + 0 * backend.to_integer(gates)
    starts = backend.cumulative_max(backend.where(rising > 0, tick_indices, -1), -1)
    reading_prefix = backend.cumulative_sum(gates * readings, -1)
    gate_prefix = backend.cumulative_sum(gates, -1)
    start_indices = backend.maximum(starts, 0)
    # Subtract exclusive prefixes to isolate readings within the latest event.
    event_sum = reading_prefix - backend.gather_last(
        reading_prefix - gates * readings, start_indices
    )
    event_count = gate_prefix - backend.gather_last(gate_prefix - gates, start_indices)
    return backend.where(count > 0, event_sum / backend.maximum(event_count, 1.0), 0.0)


def _store_batch(
    gates: FeatureArray,
    readings: FeatureArray,
    config: FeatureConfig,
    store_index: int,
    backend: ArrayBackend,
) -> list[FeatureArray]:
    prior_weight = config.store_p0
    prior_reading = config.store_y0[store_index]
    rising = gates * (1 - shift_ticks(gates, 1, backend))
    count = backend.cumulative_sum(rising, -1)
    if config.store_mode == "frame":
        precision = prior_weight + backend.cumulative_sum(gates, -1)
        weighted_sum = prior_weight * prior_reading + backend.cumulative_sum(gates * readings, -1)
    else:
        last_mean = _event_reading_sum(gates, readings, rising, count, backend)
        closed_sum = backend.cumulative_sum(rising * shift_ticks(last_mean, 1, backend), -1)
        precision = prior_weight + count
        weighted_sum = prior_weight * prior_reading + closed_sum + last_mean
    return [
        precision,
        weighted_sum,
        weighted_sum / precision,
        1 / backend.square_root(precision),
        count,
    ]


def evidence_stores(
    parts: FrameParts, config: FeatureConfig, backend: ArrayBackend
) -> FeatureArray:
    """Return (..., tick_count, 15) columns with five per store.

    The output gives P, b, b/P, 1/sqrt(P), and event count in backend
    dtype. Each reading uses that store's physical units.
    """
    columns = []
    for store_index, name in enumerate(EVIDENCE_STORE_NAMES):
        columns.extend(
            _store_batch(
                parts.store_gates[name], parts.store_readings[name], config, store_index, backend
            )
        )
    return backend.stack(columns, -1)


class EvidenceStore:
    """Track a store's evidence across ticks for one or more episodes."""

    def __init__(self, config: FeatureConfig, store_index: int) -> None:
        self._is_frame_mode = config.store_mode == "frame"
        self._prior_weight = config.store_p0
        self._prior_weighted_sum = config.store_p0 * config.store_y0[store_index]
        self._precision: FeatureArray = self._prior_weight
        self._weighted_sum: FeatureArray = self._prior_weighted_sum
        self._count: FeatureArray = 0.0
        self._closed_sum: FeatureArray = 0.0
        self._event_sum: FeatureArray = 0.0
        self._event_count: FeatureArray = 0.0
        self._previous_gate: FeatureArray = 0.0

    def step(self, gate: np.ndarray, reading: np.ndarray) -> list[FeatureArray]:
        """Return this tick's five store values as float64 arrays of shape (...,)."""
        rise = gate * (1 - self._previous_gate)
        self._previous_gate = gate
        if self._is_frame_mode:
            self._precision = self._precision + gate
            self._weighted_sum = self._weighted_sum + gate * reading
        else:
            self._update_event(gate, reading, rise)
        self._count = self._count + rise
        precision = self._precision + 0 * reading
        weighted_sum = self._weighted_sum + 0 * reading
        return [
            precision,
            weighted_sum,
            weighted_sum / precision,
            1 / np.sqrt(precision),
            self._count + 0 * reading,
        ]

    def _update_event(self, gate: np.ndarray, reading: np.ndarray, rise: np.ndarray) -> None:
        # A rising gate closes the previous event and starts a new mean.
        self._closed_sum = self._closed_sum + np.where(
            (rise > 0) & (self._count > 0),
            self._event_sum / np.maximum(self._event_count, 1.0),
            0.0,
        )
        self._event_sum = np.where(rise > 0, 0.0, self._event_sum) + gate * reading
        self._event_count = np.where(rise > 0, 0.0, self._event_count) + gate
        self._precision = self._prior_weight + self._count + rise
        last_mean = np.where(
            self._count + rise > 0, self._event_sum / np.maximum(self._event_count, 1.0), 0.0
        )
        self._weighted_sum = self._prior_weighted_sum + self._closed_sum + last_mean
