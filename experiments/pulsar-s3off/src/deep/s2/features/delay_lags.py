"""Estimate action-to-joint-velocity delay with causal lag correlations."""

from collections import deque

import numpy as np

from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.s2.features.array_backend import ArrayBackend, FeatureArray, shift_ticks
from deep.s2.features.config import FeatureConfig
from deep.s2.features.physics import FrameParts


def _pool_by_leg(products: FeatureArray) -> FeatureArray:
    return products.reshape(products.shape[:-1] + (4, 4)).mean(-1)


def delay_lags(parts: FrameParts, config: FeatureConfig, backend: ArrayBackend) -> FeatureArray:
    """Return (..., tick_count, 4 * (lag_k + 1)) correlations in rad/s.

    Columns are in lag then leg order. This keeps the input backend's
    conventions for filtering and output dtype.
    """
    speeds_rad_s = parts.joint_speeds_rad_s
    tick_indices = backend.float_range(parts.frames.shape[-2], parts.frames)
    speed_changes_rad_s = speeds_rad_s - shift_ticks(speeds_rad_s, 1, backend, axis=-2)
    speed_changes_rad_s = backend.where(tick_indices[:, None] > 0, speed_changes_rad_s, 0.0)
    decay = np.exp(-FRAME_PERIOD_S / config.lag_fade_s)
    correlations = backend.concatenate(
        [
            _pool_by_leg(
                shift_ticks(parts.last_actions, lag_ticks, backend, axis=-2) * speed_changes_rad_s
            )
            for lag_ticks in range(config.lag_k + 1)
        ]
    )
    tick_counts = (tick_indices + 1)[:, None]
    return backend.exponential_moving_sum(correlations, decay) / (1 - decay**tick_counts)


class DelayLagHistory:
    """Maintain recent action rows and exponential lag correlations."""

    def __init__(self, config: FeatureConfig, decay: float) -> None:
        self._decay = decay
        self._lag_count = config.lag_k + 1
        self._previous_speeds_rad_s = None
        self._actions: deque[np.ndarray] = deque(maxlen=self._lag_count)
        self._running_sum: FeatureArray = 0.0

    def step(self, parts: FrameParts, tick_count: int) -> np.ndarray:
        """Return float64 correlations (..., 4 * lag_count) in rad/s."""
        speeds_rad_s = parts.joint_speeds_rad_s
        speed_changes_rad_s = (
            speeds_rad_s - self._previous_speeds_rad_s
            if self._previous_speeds_rad_s is not None
            else 0 * speeds_rad_s
        )
        self._previous_speeds_rad_s = speeds_rad_s
        self._actions.appendleft(parts.last_actions)
        lagged_products = []
        for lag_ticks in range(self._lag_count):
            actions = (
                self._actions[lag_ticks]
                if lag_ticks < len(self._actions)
                else 0 * parts.last_actions
            )
            lagged_products.append(_pool_by_leg(actions * speed_changes_rad_s))
        correlations = np.concatenate(lagged_products, -1)
        self._running_sum = self._decay * self._running_sum + (1 - self._decay) * correlations
        return self._running_sum / (1 - self._decay**tick_count)
