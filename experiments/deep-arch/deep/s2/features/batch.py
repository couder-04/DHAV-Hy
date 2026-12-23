"""Build causal feature batches and normalise their real and filled values."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import ArrayLike

from deep.s1.frame_layout import FRAME_PERIOD_S, FRAME_SIZE
from deep.s2.features.array_backend import ArrayBackend, ArrayInput, FeatureArray
from deep.s2.features.backends import NumpyBackend, TorchBackend
from deep.s2.features.calibration import CalibrationInput, FeatureCalibration
from deep.s2.features.config import FeatureConfig
from deep.s2.features.delay_lags import delay_lags
from deep.s2.features.events import event_features
from deep.s2.features.evidence_stores import evidence_stores
from deep.s2.features.fast_signals import wheel_speeds_rad_s
from deep.s2.features.kinematics import physics_inputs
from deep.s2.features.physics import FramePhysics, hold_last, hold_last_array
from deep.s2.features.running_means import running_means
from deep.s2.features.thin_filter import thin_filter

if TYPE_CHECKING:
    import torch

MINIMUM_FEATURE_STD = 1e-6


class FeatureBuilder:
    """Build Stage 2 channels for one episode or a rectangular episode batch."""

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
        self._calibration = calibration

    def batch(self, frames: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Build float64 values and Boolean fill from NumPy-compatible frames.

        Input shape is (tick_count, 60) or (episode_count, tick_count, 60).
        Output arrays keep the leading axes and use config.size() channels.
        """
        frames = hold_last(frames)
        calibration = FeatureCalibration.from_saved(self._calibration)
        if frames.ndim == 2 and isinstance(self._calibration, (list, tuple)):
            raise ValueError("one episode takes one phys dict")
        return self._build(frames, calibration, NumpyBackend())

    def batch_torch(
        self,
        frames: ArrayInput,
        *,
        dtype: "torch.dtype | None" = None,
        device: "torch.device | str | int | None" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        """Build tensors from frames of shape (..., tick_count, 60).

        Output values use the requested dtype (float64 by default).
        The Boolean fill tensor has the same shape and device.
        """
        backend = TorchBackend(dtype, device)
        held_frames = cast("torch.Tensor", hold_last_array(backend.as_float_array(frames), backend))
        calibration = FeatureCalibration.from_saved(self._calibration)
        if isinstance(self._calibration, (list, tuple)) and (
            held_frames.dim() != 3 or held_frames.shape[0] != len(self._calibration)
        ):
            raise ValueError("a list of phys dicts needs frames (B, T, 60) with B = len(phys)")
        return self._build(held_frames, calibration, backend)

    def _build(
        self, frames: FeatureArray, calibration: FeatureCalibration, backend: ArrayBackend
    ) -> tuple[FeatureArray, FeatureArray]:
        if frames.shape[-1] != FRAME_SIZE:
            raise ValueError(f"frames need {FRAME_SIZE} channels, got {frames.shape}")
        config = self.config
        parts = FramePhysics(config, calibration, backend).frame_parts(frames)
        values, fills = [], []

        def append(channels: FeatureArray, fill: FeatureArray = None) -> None:
            values.append(channels)
            fills.append(backend.false_like(channels) if fill is None else fill)

        if config.phys_plus:
            append(parts.physics)
        if config.run_mean:
            append(running_means(parts, config, backend))
        if config.stores:
            append(evidence_stores(parts, config, backend))
        if config.events:
            append(event_features(parts, config, backend))
        if config.delay_lags:
            append(delay_lags(parts, config, backend))
        if config.thin_filter:
            append(*thin_filter(frames, config, backend))
        if config.age:
            tick_indices = backend.float_range(frames.shape[-2], frames)
            age_s = (tick_indices * FRAME_PERIOD_S)[:, None] + 0 * frames[..., :1]
            append(backend.concatenate([age_s, backend.log_one_plus(age_s)]))
        if config.physics_inputs:
            append(physics_inputs(frames, backend))
        if config.fast_signals:
            wheel_speed = wheel_speeds_rad_s(frames)
            jumps = backend.absolute(wheel_speed[..., 1:, :] - wheel_speed[..., :-1, :])
            first = wheel_speed[..., :1, :] * 0.0
            fill = backend.concatenate(
                [~backend.false_like(first), backend.false_like(jumps)], axis=-2
            )
            append(backend.concatenate([first, jumps], axis=-2), fill)
        if not values:
            empty = frames[..., :0]
            return empty, backend.false_like(empty)
        return backend.concatenate(values), backend.concatenate(fills)


@dataclass(frozen=True)
class FeatureNormaliser:
    """Store per-channel mean and standard deviation in the feature units.

    Each statistic has shape (channel_count,). Use float64 NumPy
    statistics for NumPy batches or tensors matching a Torch batch.
    """

    mean: FeatureArray
    std: FeatureArray

    @classmethod
    def fit(cls, values: ArrayLike, fill: ArrayLike | None = None) -> "FeatureNormaliser":
        """Fit float64 statistics from real entries of (row_count, channel_count)."""
        values = np.asarray(values, dtype=np.float64)
        if fill is not None:
            values = np.where(fill, np.nan, values)
        with np.errstate(invalid="ignore"):
            mean, std = np.nanmean(values, 0), np.nanstd(values, 0)
        return cls(
            np.nan_to_num(mean),
            np.maximum(np.nan_to_num(std, nan=1.0), MINIMUM_FEATURE_STD),
        )

    def normalise(self, values: FeatureArray, fill: FeatureArray = None) -> FeatureArray:
        """Scale (..., channel_count) values and set masked fill entries to 0."""
        scaled = (values - self.mean) / self.std
        if fill is None:
            return scaled
        if isinstance(scaled, np.ndarray):
            return np.where(fill, 0.0, scaled)
        return scaled.masked_fill(fill, 0.0)

    def to_dict(self) -> dict[str, list[float]]:
        """Serialise channel statistics under the mean and std keys."""
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, values: Mapping[str, ArrayLike]) -> "FeatureNormaliser":
        """Read saved mean and std as float64 vectors."""
        return cls(
            np.asarray(values["mean"], dtype=np.float64),
            np.asarray(values["std"], dtype=np.float64),
        )
