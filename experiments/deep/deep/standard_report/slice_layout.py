"""Tick membership for the Step 4 scoring slices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from deep.standard_report.episode_source import Episode

FIRST_EVENTS = {
    "grip": "event_slip",
    "motor": "event_saturation",
    "cmd_delay_ms": "event_action_step",
    "obs_delay_ms": "event_action_step",
}
ONSET_BINS = ("0-1s", "1-3s", "3-6s", "6-12s", ">12s")
CHANGE_BINS = ("0-1s", "1-3s", "3-6s", ">6s", "never_changed")
COMMON_SLICES = (
    ("overall", "all"),
    *(("episode_time", interval) for interval in ONSET_BINS),
    ("fall", "within_1s"),
    ("fall", "not_within_1s"),
    *((axis, interval) for axis in ("grip_change", "motor_change") for interval in CHANGE_BINS),
)
FAMILY_STARTS = (0, 1, 6, 8, 13)


@dataclass(frozen=True)
class SliceCell:
    """One scored head and one named tick subset."""

    head_index: int
    head: str
    family: str
    name: str


def slice_cells(guesses: list[str], *, is_stitched: bool = False) -> list[SliceCell]:
    """List the head and slice order used by the episodic archives."""
    result = []
    common = (*COMMON_SLICES, *STITCHED_SLICES) if is_stitched else COMMON_SLICES
    for index, head in enumerate(guesses):
        event_names = ("before", "after", "no_event") if head in FIRST_EVENTS else ("none",)
        result.extend(
            SliceCell(index, head, family, name)
            for family, name in (*common, *(("first_event", name) for name in event_names))
        )
    return result


def _last_change(clock_s: np.ndarray, values: np.ndarray) -> np.ndarray:
    known = np.isfinite(values)
    changed = np.r_[False, known[1:] & known[:-1] & (values[1:] != values[:-1])]
    latest_s = np.maximum.accumulate(np.where(changed, clock_s, -np.inf))
    elapsed_s = clock_s - latest_s
    codes = np.searchsorted([1.0, 3.0], elapsed_s, side="right")
    codes[elapsed_s > 6.0] = 3
    codes[~np.isfinite(latest_s)] = 4
    return codes


def tick_slices(episode: Episode, ticks: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return common family codes and three full-history first-event codes.

    Common codes have shape (5 families, scored ticks) and include -1 for
    a fall label censored by the end of a rollout.
    """
    clock_s = episode.time_s
    elapsed_s = clock_s[ticks] - clock_s[0]
    names = list(dict.fromkeys(FIRST_EVENTS.values()))
    labels = episode.get_labels(["fall_h10", "grip", "motor", *names])
    fall = labels[ticks, 0]
    fall_code = np.where(np.isfinite(fall), 1 - fall, -1)
    time_code = np.searchsorted([1.0, 3.0, 6.0], elapsed_s, side="right")
    time_code = np.where(elapsed_s > 12.0, 4, time_code)
    codes = np.stack(
        (
            np.zeros(len(ticks), int),
            time_code,
            fall_code,
            _last_change(clock_s, labels[:, 1])[ticks],
            _last_change(clock_s, labels[:, 2])[ticks],
        )
    ).astype(np.int8)
    event_codes = {}
    for index, name in enumerate(names, start=3):
        onset = np.flatnonzero(labels[:, index] > 0.5)
        event_codes[name] = (
            (ticks >= onset[0]).astype(np.int8) if onset.size else np.full(len(ticks), 2, np.int8)
        )
    return codes, event_codes


def common_masks(codes: np.ndarray) -> np.ndarray:
    """Expand common codes into a (slice, tick) membership matrix."""
    slices = (*FAMILY_STARTS, len(COMMON_SLICES))
    if len(codes) > len(FAMILY_STARTS):
        slices += (len(COMMON_SLICES) + len(SEAM_BINS), len(COMMON_SLICES) + len(STITCHED_SLICES))
    return np.concatenate(
        [
            family[None] == np.arange(stop - start)[:, None]
            for family, start, stop in zip(codes, slices[:-1], slices[1:], strict=True)
        ]
    )


SEAM_BINS = ("0-1s", "1-3s", "3-6s", ">6s")
SEQUENCE_BINS = ("0-12s", "12-24s", "24-48s", "48-60s")
STITCHED_SLICES = (
    *(("seam_age", interval) for interval in SEAM_BINS),
    *(("sequence_time", interval) for interval in SEQUENCE_BINS),
)


def sequence_bins(sequence_time_s: np.ndarray) -> np.ndarray:
    """Return int8 sequence-time bins for a float32 (scored_tick_count,) clock in seconds."""
    codes = np.searchsorted([12.0, 24.0, 48.0], sequence_time_s, side="right")
    return np.where((sequence_time_s >= 0) & (sequence_time_s <= 60), codes, -1).astype(np.int8)


def stitched_codes(seam_age_s: np.ndarray, sequence_time_s: np.ndarray) -> np.ndarray:
    """Return int8 (2, scored_tick_count) seam and sequence codes in that order."""
    seam = np.searchsorted([1.0, 3.0], seam_age_s, side="right")
    seam = np.where(seam_age_s > 6, 3, seam)
    return np.stack((seam, sequence_bins(sequence_time_s))).astype(np.int8)
