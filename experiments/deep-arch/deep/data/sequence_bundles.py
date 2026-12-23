"""Build per-episode sequence inputs and scoring masks."""

from collections.abc import Collection
from dataclasses import replace
from typing import Any

import numpy as np

from deep.data.bundles import (
    FeatureConfig,
    SequenceOptions,
    _Episode,
    _episode_fill,
    _next_targets,
    _selected_episodes,
    _shared_fill,
    event_tags,
    labels,
)
from deep.data.episodes import Data, bad_tick_mask
from deep.s1.history import HistoryConfig, history_features


def _sequence_inputs(
    episode: _Episode, config: FeatureConfig, options: SequenceOptions
) -> tuple[_Episode, dict[str, Any]]:
    channels = episode.channels(config)
    actions = episode.actions.astype(np.float32)
    bad_mask = bad_tick_mask(episode.truth)
    bad_ticks = np.flatnonzero(bad_mask)
    valid = np.ones(len(episode.frames), bool)
    if config.drop_after_fall and len(bad_ticks):
        # Masked exploding values can still poison the backward pass.
        channels = channels.copy()
        channels[bad_ticks[0] :] = 0.0
        actions = actions.copy()
        actions[bad_ticks[0] :] = 0.0
        valid[bad_ticks[0] :] = False
    if options.score_stride:
        valid &= np.arange(len(episode.frames)) % options.score_stride == 0
    next_frames, has_next = _next_targets(episode.frames, bad_mask, valid)
    return episode, dict(ch=channels, act=actions, valid=valid, nxt=next_frames, has_nxt=has_next)


def _episode_sequence(
    episode: _Episode,
    config: FeatureConfig,
    guess_names: list[str],
    history_config: HistoryConfig,
    options: SequenceOptions,
) -> dict[str, Any]:
    # Derive labels and tags before truncating so the cutoff does not censor
    # events that were recorded after it.
    target_values = labels(episode.truth, guess_names, options.modes, episode.time_s, episode.world)
    events, _ = event_tags(episode.truth, episode.time_s)
    if options.max_ticks:
        limit = options.max_ticks
        # Keep the original upper bound even when a caller supplies a
        # negative limit and the slice drops ticks from the end.
        stop_row = episode.start_row + min(len(episode.frames), limit)
        episode = replace(
            episode,
            frames=episode.frames[:limit],
            truth=episode.truth[:limit],
            time_s=episode.source_time_s[episode.start_row : stop_row],
            actions=episode.source_actions[episode.start_row : stop_row],
        )
        target_values, events = target_values[:limit], events[:limit]
    episode, inputs = _sequence_inputs(episode, config, options)
    channels = inputs["ch"]
    if options.include_history:
        strategy = _episode_fill(episode.episode_id, options.statistics, options.fill)
        history = history_features(channels, history_config, strategy)
    else:
        history = np.zeros((len(channels), 0), np.float32)
    return dict(
        ch=channels.astype(np.float32),
        f12=history.astype(np.float32),
        y=target_values.astype(np.float32),
        nxt=inputs["nxt"].astype(np.float32),
        act=inputs["act"],
        valid=inputs["valid"],
        has_nxt=inputs["has_nxt"],
        epi=episode.episode_id,
        t=episode.time_s,
        events=events.astype(np.float32),
        tick=np.arange(len(episode.frames)),
    )


_DEFAULT_SEQUENCE_OPTIONS = SequenceOptions()


def sequences(
    data: Data,
    config: FeatureConfig,
    guess_names: list[str],
    episode_ids: Collection[int],
    *,
    options: SequenceOptions = _DEFAULT_SEQUENCE_OPTIONS,
) -> list[dict[str, Any]]:
    """Build row-aligned sequence dictionaries for the selected episodes.

    Returns
    -------
    list of dict
        Each episode holds float32 channel, history, label, action and
        next-frame matrices of shape (tick_count, column_count). The
        boolean masks, time in seconds and integer ticks have shape
        (tick_count,). Time keeps the dtype of the collect.
    """
    history_config = replace(
        config.history_config(), fade_times_s=(), include_count=False, include_mask=False
    )
    shared_fill = _shared_fill(config.fill, options) if options.include_history else None
    episode_options = replace(options, fill=shared_fill)
    return [
        _episode_sequence(episode, config, guess_names, history_config, episode_options)
        for episode in _selected_episodes(data, config, episode_ids)
    ]
