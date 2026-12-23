"""Assemble training features and sequence inputs from episodes."""

from collections.abc import Collection, Iterable
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data.episodes import Data, bad_tick_mask, driver_of, episode_slices, world_of
from deep.data.labels import EVENT_NAMES, event_tags, labels
from deep.s1.fills import FILLS, FillStatistics, HistoryFill, MeanFill, RandomFill
from deep.s1.history import HistoryConfig, history_features, layer_columns
from deep.s1.physics_channels import PhysicsCalibration, channel_count, frame_channels
from deep.s2 import targets


@dataclass(frozen=True)
class FeatureConfig:
    """Feature-path options using the keys stored in Phase 1 configs."""

    n_raw: int = 10
    n_thin: int = 8
    thin_every: int = 5
    fades_s: tuple[float, ...] = (1.0, 3.0)
    use_count: bool = False
    use_mask: bool = True
    fill: str = "random"
    use_cmd: bool = True
    physics: bool = False
    layers: tuple[str, ...] = ("F1", "F2", "F3")
    stride: int = 4
    drop_after_fall: bool = True
    seen: str = "seen"

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "FeatureConfig":
        """Read the Phase 1 feature options, including JSON list values."""
        # Keep lists as supplied because asdict() is part of the cache key
        # and existing callers can inspect these values.
        return cls(**values)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the feature options using the original keys."""
        return asdict(self)

    def n_ch(self) -> int:
        """Return the channel width before history construction."""
        return channel_count(include_commands=self.use_cmd, include_physics=self.physics)

    def history_config(self) -> HistoryConfig:
        """Convert the saved feature options into Stage 1 history options."""
        return HistoryConfig.from_dict(vars(self))


@dataclass(frozen=True, kw_only=True)
class BundleOptions:
    """Label modes and fill policy common to features and sequences."""

    modes: dict[str, str] | None = None
    fill: HistoryFill | None = None
    statistics: FillStatistics | None = None


@dataclass(frozen=True, kw_only=True)
class SequenceOptions(BundleOptions):
    """Limit sequence length and control history and scoring rows."""

    max_ticks: int | None = None
    include_history: bool = True
    score_stride: int = 0


@dataclass(frozen=True)
class Bundle:
    """Training arrays and metadata in sampled tick order.

    Attributes
    ----------
    X, Y : ndarray of float32
        Shapes (row_count, feature_count) and (row_count, head_count).
    nxt, act : ndarray of float32
        Next observation channels (row_count, 38) and issued actions
        (row_count, 16), in recorded units.
    has_nxt : ndarray of bool
        Shape (row_count,). True if a next-frame target is valid.
    epi, tick : ndarray of int64
        Episode ID and within-episode tick, each of shape (row_count,).
        Cached bundles may omit tick.
    t : ndarray of float32
        Recorded time in seconds, shape (row_count,).
    events : ndarray of float32
        Full-rate tags sampled into shape (row_count, event_count).
    """

    X: NDArray[np.float32]
    Y: NDArray[np.float32]
    nxt: NDArray[np.float32]
    act: NDArray[np.float32]
    has_nxt: NDArray[np.bool_]
    epi: NDArray
    t: NDArray[np.float32]
    events: NDArray[np.float32]
    guesses: list[str]
    kinds: list[str]
    layer_cols: dict[str, NDArray]
    event_names: list[str] | None = None
    tick: NDArray[np.int64] | None = None


NEXT_COLS = np.r_[3:41]


def fill_stats(data: Data, config: FeatureConfig, episode_ids: Iterable[int]) -> FillStatistics:
    """Estimate fill statistics from the usable ticks of training episodes."""
    row_mask = np.isin(data.epi, list(episode_ids))
    for start, stop in episode_slices(data.epi):
        if row_mask[start]:
            bad_ticks = np.flatnonzero(bad_tick_mask(data.truth[start:stop]))
            if bad_ticks.size:
                row_mask[start + bad_ticks[0] : stop] = False
    frames = (data.seen if config.seen == "seen" else data.clean)[row_mask]
    channels = frame_channels(
        frames, include_commands=config.use_cmd, include_physics=config.physics
    )
    return FillStatistics(channels.mean(0), np.maximum(channels.std(0), 1e-6))


def _shared_fill(fill_name: str, options: BundleOptions) -> HistoryFill | None:
    if options.fill is not None:
        return options.fill
    strategy = FILLS[fill_name]
    if strategy is RandomFill:
        return RandomFill(options.statistics) if fill_name == "user" else None
    if strategy is MeanFill:
        if options.statistics is None:
            raise ValueError("zero_after_norm fill needs a mean from the training episodes")
        return MeanFill(options.statistics.mean)
    return strategy()


def _episode_fill(
    episode_id: int, statistics: FillStatistics | None, shared_fill: HistoryFill | None
) -> HistoryFill:
    if shared_fill is not None:
        return shared_fill
    if statistics is None:
        raise ValueError("random fill needs fill_stats from the training episodes")
    return RandomFill(statistics, seed=int(episode_id))


def _next_targets(
    frames: NDArray, bad_ticks: NDArray[np.bool_], current_mask: NDArray[np.bool_]
) -> tuple[NDArray, NDArray[np.bool_]]:
    next_frames = np.zeros((len(frames), len(NEXT_COLS)))
    next_frames[:-1] = frames[1:, NEXT_COLS]
    has_next = current_mask.copy()
    has_next[-1] = False
    has_next[:-1] &= ~bad_ticks[1:]
    return next_frames, has_next


def _feature_columns(
    config: FeatureConfig, history_config: HistoryConfig
) -> tuple[NDArray, dict[str, NDArray]]:
    columns_by_layer = layer_columns(config.n_ch(), history_config)
    always_include = ("count", "mask")
    layers = [
        name
        for name in ("F1", "F2", "F3") + always_include
        if name in columns_by_layer and (name in config.layers or name in always_include)
    ]
    columns = np.concatenate([columns_by_layer[name] for name in layers])
    remapped_columns = {}
    start = 0
    for name in layers:
        width = len(columns_by_layer[name])
        if width:
            remapped_columns[name] = np.arange(start, start + width)
            start += width
    return columns, remapped_columns


@dataclass(frozen=True)
class _Episode:
    """Views of one episode's arrays and the metadata used by the builders."""

    episode_id: int
    frames: NDArray
    truth: NDArray
    time_s: NDArray
    actions: NDArray
    world: dict[str, Any]
    start_row: int
    source_time_s: NDArray
    source_actions: NDArray
    calibration: PhysicsCalibration

    def channels(self, config: FeatureConfig) -> NDArray:
        return frame_channels(
            self.frames,
            include_commands=config.use_cmd,
            include_physics=config.physics,
            calibration=self.calibration,
        )


def _selected_episodes(
    data: Data, config: FeatureConfig, episode_ids: Collection[int] | None
) -> Iterable[_Episode]:
    frames = data.seen if config.seen == "seen" else data.clean
    for start, stop in episode_slices(data.epi):
        episode_id = int(data.epi[start])
        if episode_ids is not None and episode_id not in episode_ids:
            continue
        yield _Episode(
            episode_id=episode_id,
            frames=frames[start:stop],
            truth=data.truth[start:stop],
            time_s=data.t[start:stop],
            actions=data.sent[start:stop],
            world=world_of(data, episode_id),
            start_row=start,
            source_time_s=data.t,
            source_actions=data.sent,
            calibration=PhysicsCalibration.from_dict(
                data.phys.get(driver_of(data, episode_id), {})
            ),
        )


def _episode_features(
    episode: _Episode,
    config: FeatureConfig,
    guess_names: list[str],
    history_config: HistoryConfig,
    options: BundleOptions,
) -> dict[str, NDArray]:
    assert options.fill is not None
    features_by_tick = history_features(episode.channels(config), history_config, options.fill)
    kept_ticks = np.arange(0, len(episode.frames), config.stride)
    bad_mask = bad_tick_mask(episode.truth)
    if config.drop_after_fall:
        bad_ticks = np.flatnonzero(bad_mask)
        if len(bad_ticks):
            kept_ticks = kept_ticks[kept_ticks < bad_ticks[0]]
    target_values = labels(episode.truth, guess_names, options.modes, episode.time_s, episode.world)
    events, _ = event_tags(episode.truth, episode.time_s)
    next_frames, has_next = _next_targets(
        episode.frames, bad_mask, np.ones(len(episode.frames), bool)
    )
    return {
        "X": features_by_tick[kept_ticks].astype(np.float32),
        "Y": target_values[kept_ticks],
        "nxt": next_frames[kept_ticks],
        "act": episode.actions[kept_ticks],
        "has_nxt": has_next[kept_ticks],
        "epi": np.full(len(kept_ticks), episode.episode_id),
        "t": episode.time_s[kept_ticks],
        "events": events[kept_ticks],
        "tick": kept_ticks,
    }


_DEFAULT_BUNDLE_OPTIONS = BundleOptions()


def features(
    data: Data,
    config: FeatureConfig,
    guess_names: list[str],
    episode_ids: Collection[int] | None = None,
    *,
    options: BundleOptions = _DEFAULT_BUNDLE_OPTIONS,
) -> Bundle:
    """Build sampled history features and aligned training targets."""
    history_config = config.history_config()
    shared_fill = _shared_fill(config.fill, options)
    feature_parts = [
        _episode_features(
            episode,
            config,
            guess_names,
            history_config,
            replace(
                options, fill=_episode_fill(episode.episode_id, options.statistics, shared_fill)
            ),
        )
        for episode in _selected_episodes(data, config, episode_ids)
    ]
    columns, layer_mapping = _feature_columns(config, history_config)
    features_array = np.concatenate([part["X"] for part in feature_parts])
    merged = {
        name: np.concatenate([part[name] for part in feature_parts]).astype(np.float32)
        for name in ("Y", "nxt", "act", "t", "events")
    }
    return Bundle(
        X=features_array[:, columns].astype(np.float32),
        **merged,
        has_nxt=np.concatenate([part["has_nxt"] for part in feature_parts]),
        epi=np.concatenate([part["epi"] for part in feature_parts]),
        guesses=list(guess_names),
        kinds=[targets.HEAD_BY_NAME[name].kind for name in guess_names],
        layer_cols=layer_mapping,
        event_names=list(EVENT_NAMES),
        tick=np.concatenate([part["tick"] for part in feature_parts]).astype(np.int64),
    )
