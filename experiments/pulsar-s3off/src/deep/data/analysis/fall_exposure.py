"""Recover per-tick excitation and physical fall context for a collect episode."""

from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np

from deep.data.collection.excitation import (
    ExcitingSegment,
    ExcitingSegmentOptions,
    ExcitingSegments,
)
from deep.s2.targets import RECORDED_COLUMN_BY_NAME

UNKNOWN_SEGMENT = "unknown"
NONE_SEGMENT = ExcitingSegment.NONE.name
DEFAULT_PERIOD_S = 0.02


@dataclass(frozen=True)
class SegmentSchedule:
    """Resolved collection settings or the reason segment names are unavailable."""

    schedule: ExcitingSegments | None = None
    unknown_reason: str | None = None

    def names(self, elapsed_s: np.ndarray, truth: np.ndarray) -> np.ndarray:
        """Return segment names, shape (tick_count,), on the collector's clock."""
        if self.unknown_reason is not None:
            return np.full(len(elapsed_s), UNKNOWN_SEGMENT)
        if self.schedule is None:
            return np.full(len(elapsed_s), NONE_SEGMENT)
        probe = truth[:, RECORDED_COLUMN_BY_NAME["probe_active"]]
        return np.array(
            [
                NONE_SEGMENT if is_probe > 0.5 else self.schedule.active(float(seconds)).name
                for seconds, is_probe in zip(elapsed_s, probe, strict=True)
            ]
        )


def segment_schedule(metadata: dict[str, Any]) -> SegmentSchedule:
    """Load the exact excitation settings written into collect.json."""
    collect = metadata["meta"]
    args = metadata["args"]
    round3 = collect.get("round3") or {}
    is_enabled = args.get("exciting_segments", round3.get("exciting_segments"))
    if is_enabled is None and not isinstance(collect.get("args"), dict):
        return SegmentSchedule(unknown_reason="missing collect.json args")
    if not is_enabled:
        return SegmentSchedule()
    options = args.get("exciting_segment_options", round3.get("exciting_segment_options", {}))
    try:
        duration_s = float(args["duration"])
        if not np.isfinite(duration_s) or duration_s <= 0:
            raise ValueError("duration must be positive and finite")
        return SegmentSchedule(ExcitingSegments(ExcitingSegmentOptions(**options), duration_s))
    except (KeyError, TypeError, ValueError) as error:
        return SegmentSchedule(unknown_reason=f"invalid excitation settings: {error}")


@dataclass(frozen=True)
class EpisodeExposure:
    """One episode's recorded physical events and exposure by excitation type."""

    exposure_s: float
    segment_seconds: dict[str, float]
    tick_segments: np.ndarray
    fall_segment: str | None
    off_terrain_segment: str | None
    is_off_terrain_observed: bool
    is_fall_after_off_terrain: bool


def _period_s(episode: dict[str, Any]) -> float:
    period_s = episode["info"].get("period_s")
    if period_s is not None and np.isfinite(period_s) and period_s > 0:
        return float(period_s)
    intervals_s = np.diff(episode["t"].astype(np.float64))
    positive_intervals_s = intervals_s[np.isfinite(intervals_s) & (intervals_s > 0)]
    if positive_intervals_s.size:
        return float(np.median(positive_intervals_s))
    truth_periods_s = episode["truth"][:, RECORDED_COLUMN_BY_NAME["tick_s"]]
    known_periods_s = truth_periods_s[np.isfinite(truth_periods_s) & (truth_periods_s > 0)]
    return float(known_periods_s[0]) if known_periods_s.size else DEFAULT_PERIOD_S


def _event_segment(
    event_time_s: float | None, time_s: np.ndarray, tick_segments: np.ndarray
) -> str | None:
    if event_time_s is None:
        return None
    tick_index = int(np.abs(time_s - event_time_s).argmin())
    return str(tick_segments[tick_index])


def episode_exposure(episode: dict[str, Any], schedule: SegmentSchedule) -> EpisodeExposure:
    """Use observed sidecar totals and reconstruct per-tick attribution as needed."""
    truth, time_s, info = episode["truth"], episode["t"], episode["info"]
    period_s = _period_s(episode)
    elapsed_s = time_s.astype(np.float64) - float(time_s[0])
    # Collector clocks are float32 on disk but schedules run on double precision.
    if info.get("period_s") == period_s:
        elapsed_s = np.rint(elapsed_s / period_s) * period_s
    tick_segments = schedule.names(elapsed_s, truth)
    segment_seconds = info.get("segment_seconds")
    if segment_seconds is None:
        segment_seconds = {
            segment: tick_count * period_s for segment, tick_count in Counter(tick_segments).items()
        }
    fall_time_s = info.get("t_fall")
    if "t_fall" not in info:
        fall_ticks = np.flatnonzero(truth[:, RECORDED_COLUMN_BY_NAME["fall"]] > 0.5)
        if fall_ticks.size:
            fall_time_s = float(time_s[fall_ticks[0]])
    fall_segment = None
    if fall_time_s is not None:
        fall_segment = info.get("fall_segment") or _event_segment(
            fall_time_s, time_s, tick_segments
        )
    off_terrain_s = info.get("t_off_terrain")
    return EpisodeExposure(
        len(time_s) * period_s,
        segment_seconds,
        tick_segments,
        fall_segment,
        _event_segment(off_terrain_s, time_s, tick_segments),
        "t_off_terrain" in info,
        bool(info.get("fall_after_off_terrain", False)),
    )
