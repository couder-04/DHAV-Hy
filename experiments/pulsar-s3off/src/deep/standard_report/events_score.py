"""Score push and drop onset windows using a per-run negative-tick threshold."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from deep.standard_report.prediction_rows import HeadRows

EVENT_HEADS = ("push_recent", "drop_recent")


@dataclass(frozen=True)
class EventWindow:
    """One observed label onset and the scored range in its positive window."""

    key: str
    start_s: float
    end_s: float
    score_slice: slice
    delays_s: np.ndarray


def event_windows(rows: "HeadRows", heads: list[str], offset: int) -> dict[str, list[EventWindow]]:
    """Extract observed zero-to-one transitions before a cleaning cut."""
    if not heads:
        return {}
    episode = rows.episode
    full_labels = episode.get_labels(heads)
    clock_s = episode.time_s - episode.time_s[0]
    stop = len(clock_s) if episode.cut_tick < 0 else episode.cut_tick
    result: dict[str, list[EventWindow]] = {}
    for column, head in enumerate(heads):
        positive = full_labels[:, column] == 1
        starts = (
            np.flatnonzero((full_labels[: stop - 1, column] == 0) & positive[1:stop]) + 1
            if stop > 1
            else []
        )
        positive[stop:] = False
        ends = np.flatnonzero(positive & ~np.r_[positive[1:], False])
        windows = []
        for start in starts:
            end = ends[np.searchsorted(ends, start)]
            left = int(rows.ticks.searchsorted(start))
            right = int(rows.ticks.searchsorted(end + 1))
            if rows.stitched is not None and (start > rows.ticks[-1] or end < rows.ticks[0]):
                continue
            windows.append(
                EventWindow(
                    episode.key,
                    float(clock_s[start]),
                    float(clock_s[end]),
                    slice(offset + left, offset + right),
                    clock_s[rows.ticks[left:right]] - clock_s[start],
                )
            )
        result[head] = windows
    return result


def score_events(
    probability: np.ndarray,
    labels: np.ndarray,
    windows: list[EventWindow],
    average_precision: float,
) -> tuple[dict, list[dict]]:
    """Set a conservative 1% empirical false-alarm threshold and score events.

    A detection requires a strict exceedance. Event delay uses the actual
    clock and is undefined for a missed event.
    """
    negatives = probability[labels == 0]
    maximum_alarms = len(negatives) // 100
    rank = len(negatives) - maximum_alarms - 1
    threshold = float(np.partition(negatives, rank)[rank]) if rank >= 0 else np.nan
    results = []
    for event in windows:
        detected = np.flatnonzero(probability[event.score_slice] > threshold)
        results.append(
            {
                "episode": event.key,
                "start_s": event.start_s,
                "end_s": event.end_s,
                "scored_positive_ticks": len(event.delays_s),
                "detected": bool(detected.size) if rank >= 0 else None,
                "delay_s": float(event.delays_s[detected[0]]) if detected.size else None,
            }
        )
    delays = [event["delay_s"] for event in results if event["detected"]]
    return (
        {
            "n_events": len(windows),
            "n_detected": len(delays) if rank >= 0 else None,
            "detection_rate": len(delays) / len(windows) if windows and rank >= 0 else None,
            "median_delay_s": float(np.median(delays)) if delays else None,
            "pr_auc": average_precision,
            "threshold": threshold,
            "n_negative_ticks": len(negatives),
            "false_alarm_rate": float((negatives > threshold).mean()) if rank >= 0 else None,
        },
        results,
    )
