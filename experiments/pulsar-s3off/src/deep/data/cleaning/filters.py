"""Identify usable rows and training episodes in a pack."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data.cleaning.rules import episode_cut
from deep.data.pack.view import PackedView
from deep.data.split.builder import SETS


@dataclass(frozen=True)
class EpisodeFilters:
    """Pack-order arrays for cuts, blow-ups, and nonfinite frame rows."""

    cut_ticks: NDArray[np.int64]
    blowup_episodes: NDArray[np.bool_]
    nonfinite_rows: NDArray[np.bool_]

    @classmethod
    def empty(cls, view: PackedView) -> "EpisodeFilters":
        """Allocate filters before scanning the selected episodes."""
        episode_count = len(view.offsets) - 1
        return cls(
            np.full(episode_count, -1, np.int64),
            np.zeros(episode_count, bool),
            np.zeros(int(view.offsets[-1]), bool),
        )

    def record(
        self, episode: dict[str, Any], stop_tick: int, *, is_blowup: bool
    ) -> NDArray[np.bool_]:
        """Record the cut and return a pre-cut nonfinite row mask."""
        episode_index = episode["e"]
        self.blowup_episodes[episode_index] = is_blowup
        self.cut_ticks[episode_index] = stop_tick if stop_tick < len(episode["t"]) else -1
        is_frame_finite = (
            np.isfinite(episode["seen"]).all(1)
            & np.isfinite(episode["clean"]).all(1)
            & np.isfinite(episode["act"]).all(1)
        )
        bad_rows = ~is_frame_finite[:stop_tick]
        start_row = episode["rows"][0]
        self.nonfinite_rows[start_row : start_row + stop_tick] = bad_rows
        return bad_rows


def _scan_filters(view: PackedView) -> EpisodeFilters:
    values = EpisodeFilters.empty(view)
    for episode in view.episodes(names=("seen", "clean", "act", "truth", "t")):
        stop_tick, is_blowup, _ = episode_cut(np.asarray(episode["truth"]))
        values.record(episode, stop_tick, is_blowup=is_blowup)
    return values


def filters(view: PackedView, *, episode_filters: EpisodeFilters | None = None) -> dict[str, Any]:
    """Return row and episode masks in pack order.

    The row_ok and train_rows arrays have dtype bool and shape
    (row_count,). The bool episode_blowup array and int64 episode_cut
    array have shape (episode_count,). Cut positions are in ticks,
    with -1 for uncut episodes. Counts cover the view's episodes.
    """
    values = episode_filters if episode_filters is not None else _scan_filters(view)
    row_ok = np.zeros(int(view.offsets[-1]), bool)
    for episode_index in view.episode_indices:
        start_row, stop_row = map(int, view.offsets[episode_index : episode_index + 2])
        cut_tick = values.cut_ticks[episode_index]
        end_row = stop_row if cut_tick < 0 else start_row + int(cut_tick)
        row_ok[start_row:end_row] = True
    row_ok &= ~values.nonfinite_rows
    episode_count = len(view.offsets) - 1
    train_episodes = np.zeros(episode_count, bool)
    train_episodes[view.episode_indices] = np.asarray(view.arrays["epi_set"])[
        view.episode_indices
    ] == SETS.index("train")
    kept_episodes = train_episodes & ~values.blowup_episodes
    episode_of_row = np.repeat(np.arange(episode_count), np.diff(view.offsets))
    train_rows = row_ok & kept_episodes[episode_of_row]
    selected = np.zeros(episode_count, bool)
    selected[view.episode_indices] = True
    selected_rows = selected[episode_of_row]
    counts = dict(
        rows_view=int(selected_rows.sum()),
        rows_ok=int(row_ok.sum()),
        rows_cut=int((selected_rows & ~row_ok & ~values.nonfinite_rows).sum()),
        rows_nonfinite_masked=int(values.nonfinite_rows[selected_rows].sum()),
        episodes_view=int(selected.sum()),
        episodes_cut=int((values.cut_ticks[selected] >= 0).sum()),
        episodes_blowup=int(values.blowup_episodes[selected].sum()),
        episodes_blowup_train=int((values.blowup_episodes & train_episodes).sum()),
        train_rows=int(train_rows.sum()),
        train_episodes_kept=int(kept_episodes.sum()),
    )
    return dict(
        row_ok=row_ok,
        train_rows=train_rows,
        episode_blowup=values.blowup_episodes,
        episode_cut=values.cut_ticks,
        counts=counts,
    )
