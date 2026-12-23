"""Compute causal whole-episode averages in batch or one tick at a time."""

from deep.s2.features.array_backend import ArrayBackend, FeatureArray
from deep.s2.features.config import FeatureConfig
from deep.s2.features.physics import FrameParts


def _mean_inputs(parts: FrameParts, config: FeatureConfig, backend: ArrayBackend) -> FeatureArray:
    channels = {"frame": parts.frames, "phys_plus": parts.physics}
    return backend.concatenate([channels[source] for source in config.run_mean_of])


def running_means(parts: FrameParts, config: FeatureConfig, backend: ArrayBackend) -> FeatureArray:
    """Average inputs through each tick of (..., tick_count, channel_count)."""
    values = _mean_inputs(parts, config, backend)
    tick_counts = (backend.float_range(parts.frames.shape[-2], parts.frames) + 1)[:, None]
    return backend.cumulative_sum(values, -2) / tick_counts


class RunningMean:
    """Accumulate float64 frame and enhanced physics channels."""

    def __init__(self, config: FeatureConfig, backend: ArrayBackend) -> None:
        self.config = config
        self.backend = backend
        self._sum = 0.0

    def step(self, parts: FrameParts, tick_count: int) -> FeatureArray:
        """Return the updated mean with shape (..., channel_count)."""
        self._sum = self._sum + _mean_inputs(parts, self.config, self.backend)
        return self._sum / tick_count
