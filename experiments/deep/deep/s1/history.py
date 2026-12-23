"""Build raw, thinned, and exponentially faded sensor histories."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypedDict

import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import lfilter

from deep.s1.fills import HistoryFill
from deep.s1.frame_layout import FRAME_PERIOD_S


class _SavedHistoryConfig(TypedDict):
    n_raw: int
    n_thin: int
    thin_every: int
    fades_s: tuple[float, ...]
    use_count: bool
    use_mask: bool
    fill: str


@dataclass(frozen=True)
class HistoryConfig:
    """Configure frame ages, fading times, and optional history indicators.

    The fill name is saved with the configuration. History builders
    receive the corresponding fill instance explicitly.
    """

    raw_frame_count: int = 10
    thinned_frame_count: int = 8
    thin_every_ticks: int = 5
    fade_times_s: tuple[float, ...] = (1.0, 3.0)
    include_count: bool = False
    include_mask: bool = False
    fill_name: str = "random"

    def to_dict(self) -> _SavedHistoryConfig:
        """Write the history keys used in saved run configurations."""
        return {
            "n_raw": self.raw_frame_count,
            "n_thin": self.thinned_frame_count,
            "thin_every": self.thin_every_ticks,
            "fades_s": self.fade_times_s,
            "use_count": self.include_count,
            "use_mask": self.include_mask,
            "fill": self.fill_name,
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, object]) -> "HistoryConfig":
        """Read history options from saved run configurations."""
        fades_s = values.get("fades_s", cls.fade_times_s)
        if not isinstance(fades_s, (list, tuple)):
            raise ValueError("fades_s must be a sequence of fade times in seconds")
        return cls(
            raw_frame_count=_saved_int(values, "n_raw", cls.raw_frame_count),
            thinned_frame_count=_saved_int(values, "n_thin", cls.thinned_frame_count),
            thin_every_ticks=_saved_int(values, "thin_every", cls.thin_every_ticks),
            fade_times_s=tuple(fades_s),
            include_count=bool(values.get("use_count", cls.include_count)),
            include_mask=bool(values.get("use_mask", cls.include_mask)),
            fill_name=str(values.get("fill", cls.fill_name)),
        )

    @property
    def depth_frames(self) -> int:
        """Return the capacity of the history buffer in frames."""
        return self.raw_frame_count + self.thinned_frame_count * self.thin_every_ticks

    @property
    def fade_per_tick(self) -> np.ndarray:
        """Return one float64 exponential decay factor per fade."""
        return np.exp(-FRAME_PERIOD_S / np.asarray(self.fade_times_s, dtype=np.float64)).reshape(-1)

    @property
    def frame_ages(self) -> list[int]:
        """Return raw and thinned row ages in ticks and feature order."""
        raw_ages = list(range(self.raw_frame_count - 1, -1, -1))
        thinned_ages = [
            self.raw_frame_count + self.thin_every_ticks * row_index
            for row_index in reversed(range(self.thinned_frame_count))
        ]
        return raw_ages + thinned_ages

    def feature_size(self, channel_count: int) -> int:
        """Return the number of scalar features for the given channel width."""
        frame_count = self.raw_frame_count + self.thinned_frame_count
        feature_size = channel_count * (frame_count + len(self.fade_times_s))
        return feature_size + int(self.include_count) + frame_count * int(self.include_mask)


def _saved_int(values: Mapping[str, object], name: str, default: int) -> int:
    value = values.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def _checked_fill(fill: HistoryFill, first_frame: np.ndarray, depth: int) -> np.ndarray:
    if depth < 1:
        raise ValueError("history depth must be at least one frame")
    frames = np.asarray(fill.fill(first_frame, depth), dtype=np.float64)
    expected_shape = (depth, first_frame.size)
    if frames.shape != expected_shape:
        raise ValueError(f"history fill must return shape {expected_shape}, got {frames.shape}")
    # Same tolerance as the old check, so a float32 custom fill stays valid.
    if not np.allclose(frames[-1], first_frame):
        raise ValueError("history fill's newest row must equal the first frame")
    return frames


class LayeredHistory:
    """Track recent frames and bias-corrected running averages for an episode.

    Call reset with the first frame, then push each subsequent frame
    at the policy rate. Each frame is a vector of length channel_count.
    """

    def __init__(self, config: HistoryConfig, channel_count: int, fill: HistoryFill) -> None:
        self.config = config
        self.channel_count = channel_count
        self.fill = fill
        self._fade_per_tick = config.fade_per_tick[:, None]
        self._frame_ages = np.asarray(config.frame_ages, dtype=np.intp)
        self.buffer = np.empty((0, channel_count), dtype=np.float64)
        self.running_sums = np.zeros((len(self._fade_per_tick), channel_count))
        self.frames_seen = 0

    def reset(self, first_frame: ArrayLike) -> None:
        """Initialize the buffer and start the averages from the first frame."""
        frame = np.asarray(first_frame, dtype=np.float64)
        if frame.shape != (self.channel_count,):
            raise ValueError(f"first frame must have shape ({self.channel_count},)")
        self.buffer = _checked_fill(self.fill, frame, self.config.depth_frames)
        self.running_sums = np.zeros((len(self._fade_per_tick), self.channel_count))
        self.frames_seen = 0
        self._update_averages(frame)

    def push(self, frame: ArrayLike) -> None:
        """Advance by one tick and update all history layers."""
        if self.frames_seen == 0:
            raise RuntimeError("reset the history before pushing a frame")
        new_frame = np.asarray(frame, dtype=np.float64)
        if new_frame.shape != (self.channel_count,):
            raise ValueError(f"frame must have shape ({self.channel_count},)")
        self.buffer = np.vstack([self.buffer[1:], new_frame])
        self._update_averages(new_frame)

    def _update_averages(self, frame: np.ndarray) -> None:
        decay = self._fade_per_tick
        self.running_sums = decay * self.running_sums + (1 - decay) * frame
        self.frames_seen += 1

    @property
    def averages(self) -> np.ndarray:
        """Return bias-corrected means of shape (fade_count, channel_count), float64."""
        if self.frames_seen == 0:
            raise RuntimeError("reset the history before reading averages")
        # An array of exponents uses the same power operation as the batch
        # form. A scalar exponent can take a square shortcut on tick two.
        exponents = np.array([self.frames_seen, self.frames_seen])
        correction = 1 - (self._fade_per_tick**exponents)[:, :1]
        return self.running_sums / correction

    def features(self) -> np.ndarray:
        """Return the features of the newest tick.

        Returns
        -------
        np.ndarray
            float64, shape (feature_size,): F1 raw rows and F2 thinned rows (oldest age first,
            channel_count values each), F3 bias-corrected fades, then the optional count
            `min(frames_seen, depth_frames) / depth_frames` and the optional mask, one value per
            F1/F2 row: 1.0 for a real frame, 0.0 for a start fill.
        """
        if self.frames_seen == 0:
            raise RuntimeError("reset the history before reading features")
        frame_rows = self.config.depth_frames - 1 - self._frame_ages
        parts = [self.buffer[frame_rows].ravel(), self.averages.ravel()]
        if self.config.include_count:
            depth = self.config.depth_frames
            parts.append(np.array([min(self.frames_seen, depth) / depth]))
        if self.config.include_mask:
            parts.append((self._frame_ages < self.frames_seen).astype(np.float64))
        return np.concatenate(parts)


def history_features(channels: ArrayLike, config: HistoryConfig, fill: HistoryFill) -> np.ndarray:
    """Build float64 history features for an episode in one pass.

    Parameters
    ----------
    channels : array_like
        One nonempty episode of shape (tick_count, channel_count).
    config : HistoryConfig
        Layout, fades, and optional indicators.
    fill : HistoryFill
        Strategy for rows preceding the first frame.

    Returns
    -------
    np.ndarray
        float64 features of shape (tick_count, feature_size), row t equal to
        `LayeredHistory.features()` after tick t (same layout, count and mask meaning:
        mask 1.0 = real frame, 0.0 = start fill).
    """
    channels = np.asarray(channels, dtype=np.float64)
    tick_count, _ = channels.shape
    depth = config.depth_frames
    padding = _checked_fill(fill, channels[0], depth)
    frames = np.concatenate([padding[:-1], channels], axis=0)
    frame_ages = np.asarray(config.frame_ages, dtype=np.intp)
    rows = (depth - 1) + np.arange(tick_count)[:, None] - frame_ages[None, :]
    frames_seen = np.arange(1, tick_count + 1)[:, None]
    averages = [
        lfilter([1 - decay], [1, -decay], channels, axis=0) / (1 - decay**frames_seen)
        for decay in config.fade_per_tick
    ]
    parts = [frames[rows].reshape(tick_count, -1)]
    if averages:
        parts.append(np.stack(averages, axis=1).reshape(tick_count, -1))
    if config.include_count:
        parts.append(np.minimum(frames_seen, depth) / depth)
    if config.include_mask:
        parts.append((frame_ages[None, :] < frames_seen).astype(np.float64))
    return np.concatenate(parts, axis=1)


def layer_columns(channel_count: int, config: HistoryConfig) -> dict[str, np.ndarray]:
    """Return feature indices for F1, F2, F3, and enabled indicators."""
    raw_end = channel_count * config.raw_frame_count
    thinned_end = raw_end + channel_count * config.thinned_frame_count
    fade_end = thinned_end + channel_count * len(config.fade_times_s)
    columns = {
        "F1": np.arange(raw_end),
        "F2": np.arange(raw_end, thinned_end),
        "F3": np.arange(thinned_end, fade_end),
    }
    if config.include_count:
        columns["count"] = np.array([fade_end])
    if config.include_mask:
        mask_start = fade_end + int(config.include_count)
        columns["mask"] = np.arange(mask_start, config.feature_size(channel_count))
    return columns


def episode_started(policy_history: ArrayLike, *, tolerance: float = 1e-6) -> bool:
    """Detect the evaluator's reset, which fills its history with copies.

    The float64-converted input axes are (history_length, frame_size).
    """
    frames = np.asarray(policy_history, dtype=np.float64)
    return bool(len(frames) > 1 and np.all(np.abs(frames - frames[-1]) < tolerance))


def history_fill(
    tick_count: int, channel_count: int, config: HistoryConfig | None = None
) -> np.ndarray:
    """Mark history entries that precede the first real frame.

    Return a Boolean array of shape (tick_count, history_feature_count).
    Only the raw and thinned frame columns can contain fill.
    """
    config = HistoryConfig() if config is None else config
    feature_count = config.feature_size(channel_count)
    ages_ticks = np.asarray(config.frame_ages)
    is_filled = ages_ticks[None, :] >= np.arange(1, tick_count + 1)[:, None]
    fill = np.zeros((tick_count, feature_count), bool)
    frame_columns = channel_count * (config.raw_frame_count + config.thinned_frame_count)
    fill[:, :frame_columns] = np.repeat(is_filled, channel_count, axis=1)
    return fill
