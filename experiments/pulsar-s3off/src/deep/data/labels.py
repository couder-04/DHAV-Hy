"""Derive supervised labels and event tags from episode truth."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data.episodes import Data, episode_slices, first_bad, world_of
from deep.s2 import targets

# Allow float32 clock roundoff while keeping the slack below one tick.
HORIZON_SLACK_S = 1e-4
# The kicked start ends before the first scheduled push can start.
PUSH_KICK_S = 0.85
EVENT_NAMES = ["t_since_start", "slip_seen", "sat_seen", "t_to_fall"]
USE_UNDEFINED = 5.0
USE_CLIP = 2.0


def _clock_s(truth: NDArray, time_s: NDArray | None) -> NDArray[np.float64]:
    if time_s is not None:
        return np.asarray(time_s, np.float64)
    periods_s = truth[:, targets.RECORDED_COLUMN_BY_NAME["tick_s"]].astype(np.float64)
    periods_s = np.where(np.isfinite(periods_s) & (periods_s > 0), periods_s, 0.02)
    return np.concatenate([[0.0], np.cumsum(periods_s[:-1])])[: len(truth)]


def fall_within(truth: NDArray, time_s: NDArray | None, horizon_s: float) -> NDArray[np.float64]:
    """Label falls within the horizon and censor unobserved time.

    Returns
    -------
    ndarray of float64
        Array of shape (tick_count,). One marks a fall within the
        horizon in seconds. Zero marks a fully observed negative.
        NaN marks censored ticks, invalid rollouts and ticks after a fall.
    """
    clock_s = _clock_s(truth, time_s)
    values = np.full(len(clock_s), np.nan)
    if not len(clock_s):
        return values
    first_bad_tick, is_fall = first_bad(truth)
    if first_bad_tick is None:
        values[clock_s + horizon_s <= clock_s[-1] + HORIZON_SLACK_S] = 0.0
    elif is_fall:
        through_fall = slice(None, first_bad_tick + 1)
        values[through_fall] = (
            clock_s[first_bad_tick] - clock_s[through_fall] <= horizon_s + HORIZON_SLACK_S
        ).astype(float)
    return values


def push_label(values: NDArray, elapsed_s: NDArray, world: Mapping[str, Any] | None) -> NDArray:
    """Keep positive push labels for forces that were actually applied.

    Parameters
    ----------
    values, elapsed_s : ndarray
        Push flags in the recorded float dtype and elapsed seconds,
        both of shape (tick_count,).
    world : mapping or None
        World parameters by name. With zero scheduled push strength,
        only the kicked start can have a positive label.

    Returns
    -------
    ndarray
        Corrected flags, with the input shape and float dtype.
    """
    if not world or "push_dv" not in world or float(world["push_dv"]) != 0.0:
        return values
    keep = (
        elapsed_s < PUSH_KICK_S if int(world.get("start", 0)) == 3 else np.zeros(len(values), bool)
    )
    return np.where(keep | np.isnan(values), values, 0.0)


def _recorded_label(truth: NDArray, head_name: str, mode: str) -> NDArray:
    recorded_columns = targets.RECORDED_COLUMN_BY_NAME
    if mode == "M1" or head_name not in targets.LABEL_MODES:
        column = recorded_columns[head_name]
        if column >= truth.shape[1]:
            if head_name == "drop_recent_v3":
                return truth[:, recorded_columns["drop_recent"]]
            return np.full(len(truth), np.nan, truth.dtype)
        values = truth[:, column]
        if head_name == "drop_recent_v3":
            return np.where(np.isfinite(values), values, truth[:, recorded_columns["drop_recent"]])
        return values
    mode_columns = targets.LABEL_MODES[head_name]
    if mode == "M3":
        return truth[:, recorded_columns[mode_columns["M3"]]]
    if mode == "M2":
        event = "event_slip" if head_name == "grip" else "event_saturation"
        has_seen_event = np.maximum.accumulate(truth[:, recorded_columns[event]] > 0.5)
        return np.where(
            has_seen_event,
            truth[:, recorded_columns[head_name]],
            truth[:, recorded_columns[mode_columns["M2"]]],
        )
    raise ValueError(mode)


def labels(
    truth: NDArray,
    guess_names: Sequence[str],
    modes: Mapping[str, str] | None = None,
    time_s: NDArray | None = None,
    world: Mapping[str, Any] | None = None,
) -> NDArray:
    """Read or derive ordered training targets for one episode.

    Parameters
    ----------
    truth : ndarray
        Collected truth of shape (tick_count, recorded_head_count).
    time_s : ndarray or None
        Recorded seconds of shape (tick_count,), or use tick durations.

    Returns
    -------
    ndarray
        Shape (tick_count, head_count), in each head's physical units.
        Keep the recorded dtype unless a float64 fall head promotes it.
    """
    mode_by_head = modes or {}
    columns = []
    for head_name in guess_names:
        if head_name in targets.FALL_HORIZON_S:
            columns.append(fall_within(truth, time_s, targets.FALL_HORIZON_S[head_name]))
            continue
        values = _recorded_label(truth, head_name, mode_by_head.get(head_name, "M1"))
        if head_name.startswith("use_"):
            values = use_label(values)
        if head_name == "push_recent" and len(truth):
            recorded = targets.RECORDED_COLUMN_BY_NAME["push_recent_configured"]
            configured = truth[:, recorded] if truth.shape[1] > recorded else None
            if configured is not None and np.isfinite(configured).all():
                values = configured
            else:
                clock_s = _clock_s(truth, time_s)
                values = push_label(values, clock_s - clock_s[0], world)
                if configured is not None:
                    values = np.where(np.isfinite(configured), configured, values)
        columns.append(values)
    return np.stack(columns, axis=1)


def episode_labels(
    data: Data,
    guess_names: Sequence[str],
    modes: Mapping[str, str] | None = None,
    *,
    rows: NDArray[np.bool_] | None = None,
) -> NDArray:
    """Align episode targets to a boolean mask over the recorded rows.

    Returns
    -------
    ndarray
        Shape (selected_row_count, head_count), in each head's units and
        the promoted label dtype. Labels use the full selected episodes
        before applying the mask of shape (row_count,).
    """
    selected = []
    for start, stop in episode_slices(data.epi):
        if rows is not None and not rows[start:stop].any():
            continue
        episode_id = int(data.epi[start])
        values = labels(
            data.truth[start:stop],
            guess_names,
            modes,
            data.t[start:stop],
            world_of(data, episode_id),
        )
        selected.append(values if rows is None else values[rows[start:stop]])
    return np.concatenate(selected) if selected else np.zeros((0, len(guess_names)))


def event_tags(truth: NDArray, time_s: NDArray | None) -> tuple[NDArray[np.float64], list[str]]:
    """Mark the full-rate event history of one episode.

    Returns
    -------
    tags : ndarray of float64
        Shape (tick_count, 4). Elapsed seconds, cumulative slip and
        saturation flags, and seconds until the first invalid tick.
        The last column is NaN for episodes without any fall flag.
    names : list of str
        Column names in tag order.
    """
    clock_s = _clock_s(truth, time_s)
    tags = np.zeros((len(clock_s), len(EVENT_NAMES)))
    if not len(clock_s):
        return tags, list(EVENT_NAMES)
    recorded_columns = targets.RECORDED_COLUMN_BY_NAME
    slip_columns = [recorded_columns[f"slip_flag_{wheel}"] for wheel in targets.WHEEL_NAMES]
    has_slip = (truth[:, slip_columns] > 0.5).any(1)
    tags[:, 0] = clock_s - clock_s[0]
    tags[:, 1] = np.maximum.accumulate(has_slip)
    tags[:, 2] = np.maximum.accumulate(truth[:, recorded_columns["saturated"]] > 0.5)
    first_bad_tick, _ = first_bad(truth)
    has_fall = bool((truth[:, recorded_columns["fall"]] > 0.5).any())
    tags[:, 3] = (
        clock_s[first_bad_tick] - clock_s if first_bad_tick is not None and has_fall else np.nan
    )
    return tags, list(EVENT_NAMES)


def use_label(values: NDArray) -> NDArray:
    """Censor undefined load ratios and clip the remaining unitless values."""
    values = np.where(values > USE_UNDEFINED, np.nan, values)
    return np.minimum(values, USE_CLIP)
