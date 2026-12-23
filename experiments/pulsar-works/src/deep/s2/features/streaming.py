"""Build causal Stage 2 features one frame at a time."""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.s2.features.backends import NumpyBackend
from deep.s2.features.calibration import CalibrationInput, FeatureCalibration
from deep.s2.features.config import EVENT_NAMES, EVIDENCE_STORE_NAMES, FeatureConfig
from deep.s2.features.delay_lags import DelayLagHistory
from deep.s2.features.events import EventHistory
from deep.s2.features.evidence_stores import EvidenceStore
from deep.s2.features.fast_signals import wheel_speeds_rad_s
from deep.s2.features.kinematics import physics_inputs
from deep.s2.features.physics import FramePhysics
from deep.s2.features.running_means import RunningMean
from deep.s2.features.thin_filter import ThinnedHistory


class FeatureStream:
    """Accumulate float64 feature values and Boolean fill one tick at a time.

    Call reset at each episode boundary. Each frame has shape (60,) or
    (episode_count, 60). For parallel episodes, calibration can hold a
    saved dictionary per episode.
    """

    def __init__(
        self,
        config: FeatureConfig | Mapping[str, Any] | None = None,
        calibration: CalibrationInput = None,
    ) -> None:
        self.config = (
            config.validate()
            if isinstance(config, FeatureConfig)
            else FeatureConfig.from_dict(config)
        )
        self._backend = NumpyBackend()
        self._physics = FramePhysics(
            self.config, FeatureCalibration.from_saved(calibration), self._backend
        )
        self._history_depth = max(self.config.thinned_ages_ticks()) + self.config.thin_box
        self._lag_decay = np.exp(-FRAME_PERIOD_S / self.config.lag_fade_s)
        self._previous_frame: np.ndarray | float
        self.reset()

    @property
    def filled_frame(self) -> np.ndarray | float:
        """Return the last float64 frame after hold-last, or 0.0 after reset."""
        return self._previous_frame

    def reset(self) -> None:
        """Clear the saved frame and all per-episode recursions."""
        self._tick_count = 0
        self._previous_frame = 0.0
        self._mean = RunningMean(self.config, self._backend)
        self._stores = {
            name: EvidenceStore(self.config, index)
            for index, name in enumerate(EVIDENCE_STORE_NAMES)
        }
        self._events = {name: EventHistory(self.config.peak_keep) for name in EVENT_NAMES}
        self._lags = DelayLagHistory(self.config, self._lag_decay)
        self._thin = ThinnedHistory(self.config, self._history_depth)

    def step(self, frame: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Return float64 values and Boolean fill of shape (..., channel_count)."""
        config = self.config
        frame = self._backend.as_float_array(frame)
        frame = np.where(np.isfinite(frame), frame, self._previous_frame)
        previous = self._previous_frame
        self._previous_frame = frame
        parts = self._physics.frame_parts(frame, time_axes=0)
        tick_index = self._tick_count
        self._tick_count += 1
        values, fills = [], []

        def append(channels: np.ndarray, fill: np.ndarray | None = None) -> None:
            values.append(channels)
            fills.append(np.zeros(channels.shape, bool) if fill is None else fill)

        if config.phys_plus:
            append(parts.physics)
        if config.run_mean:
            append(self._mean.step(parts, self._tick_count))
        if config.stores:
            store_columns = [
                column
                for name, store in self._stores.items()
                for column in store.step(parts.store_gates[name], parts.store_readings[name])
            ]
            append(np.stack(store_columns, -1))
        if config.events:
            event_columns = [
                column
                for name, event in self._events.items()
                for column in event.step(
                    parts.event_states[name], parts.event_magnitudes[name], tick_index
                )
            ]
            append(np.stack(event_columns, -1))
        if config.delay_lags:
            append(self._lags.step(parts, self._tick_count))
        if config.thin_filter:
            append(*self._thin.step(frame, tick_index))
        if config.age:
            age_s = tick_index * FRAME_PERIOD_S + 0 * frame[..., :1]
            append(np.concatenate([age_s, np.log1p(age_s)], -1))
        if config.physics_inputs:
            append(physics_inputs(frame, self._backend))
        if config.fast_signals:
            speed = wheel_speeds_rad_s(frame)
            append(
                (
                    np.abs(speed - wheel_speeds_rad_s(previous))
                    if tick_index
                    else np.zeros_like(speed)
                ),
                np.full(speed.shape, tick_index == 0, dtype=bool),
            )
        if not values:
            return frame[..., :0], np.zeros(frame.shape[:-1] + (0,), bool)
        return np.concatenate(values, -1), np.concatenate(fills, -1)

    def stream_episode(self, frames: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Reset and stream a (tick_count, 60) episode in tick order.

        Return float64 values and Boolean fill of shape
        (tick_count, channel_count).
        """
        self.reset()
        values, fill = zip(
            *(self.step(frame) for frame in self._backend.as_float_array(frames)), strict=True
        )
        return np.stack(values), np.stack(fill)
