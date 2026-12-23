"""Map a stitched sequence to its source rows, elapsed times and chunk boundaries."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from deep.s1.frame_layout import FRAME_PERIOD_S
from deep.training.stitched_sampler import StitchedSequence
from deep.training.store import Store

ROBOT_VALUE_HEADS = (
    "payload",
    "payload_z",
    "motor",
    "battery_r",
    "bus_sag",
    "cmd_delay_ms",
    "obs_delay_ms",
    "tick_s",
)


def robot_segment_keys(sequence_id: np.ndarray, episode: np.ndarray) -> np.ndarray:
    """Return per-tick int64 (tick, 2) keys for scoring robot-value heads.

    Both inputs are (tick,) int64 arrays from a stitched validation file.
    Columns in the result are sequence id and the original episode id.
    """
    return np.stack([sequence_id, episode], axis=1).astype(np.int64, copy=False)


def episode_durations_s(store: Store) -> np.ndarray:
    """Return float64 seconds (episode,), including one tick interval after the last row."""
    durations_s = []
    for metadata in store.meta:
        time_s = np.asarray(metadata["t"], dtype=np.float64)
        span_s = time_s[-1] - time_s[0]
        period_s = span_s / (len(time_s) - 1) if len(time_s) > 1 else FRAME_PERIOD_S
        durations_s.append(span_s + period_s)
    return np.asarray(durations_s, dtype=np.float64)


@dataclass(frozen=True)
class SequenceRows:
    """Flat store row indices and per-tick stitched metadata.

    The row, sequence and episode indices are (tick,) int64. Seam age
    and sequence time are (tick,) float64 seconds on the host.
    """

    row_indices: np.ndarray
    sequence_id: np.ndarray
    episode_indices: np.ndarray
    seam_age_s: np.ndarray
    sequence_time_s: np.ndarray

    def chunks(self, chunk_s: float) -> Iterator[slice]:
        """Yield nonempty row slices in consecutive windows of chunk_s seconds."""
        windows = np.floor(self.sequence_time_s / chunk_s)
        boundaries = np.flatnonzero(windows[1:] != windows[:-1]) + 1
        starts = np.r_[0, boundaries]
        stops = np.r_[boundaries, len(windows)]
        for start, stop in zip(starts, stops, strict=True):
            yield slice(int(start), int(stop))


def sequence_rows(
    sequence: StitchedSequence, store: Store, durations_s: np.ndarray
) -> SequenceRows:
    """Index concatenated episodes without copying the store's channels or labels."""
    row_indices, seam_ages_s, sequence_times_s = [], [], []
    elapsed_s = 0.0
    for episode_index in sequence.episode_indices:
        times_s = np.asarray(store.meta[episode_index]["t"], dtype=np.float64)
        seam_age_s = times_s - times_s[0]
        seam_ages_s.append(seam_age_s)
        sequence_times_s.append(elapsed_s + seam_age_s)
        elapsed_s += durations_s[episode_index]
        row_indices.append(np.arange(store.off[episode_index], store.off[episode_index + 1]))
    episode_indices = np.asarray(sequence.episode_indices, dtype=np.int64)
    flat_rows = np.concatenate(row_indices)
    return SequenceRows(
        flat_rows,
        np.full(len(flat_rows), sequence.sequence_id, dtype=np.int64),
        np.repeat(episode_indices, store.lens[episode_indices]),
        np.concatenate(seam_ages_s),
        np.concatenate(sequence_times_s),
    )
