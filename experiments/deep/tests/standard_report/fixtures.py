"""Small in-memory episodes for checking report arithmetic."""

import sys
from collections.abc import Collection, Iterator
from pathlib import Path

import numpy as np

from deep.s0.physics import ROBOT_MASS_KG
from deep.s1.frame_layout import FRAME_SIZE
from deep.s2.targets import HEAD_BY_NAME
from deep.standard_report.csv_diff import read_rows
from deep.standard_report.episode_source import Episode, EpisodeSource

TICK_COUNT = 8
PERIOD_S = 0.5


class SyntheticEpisode(Episode):
    """Supply known labels without running a simulator."""

    def get_labels(self, heads: Collection[str], modes: object = None) -> np.ndarray:
        """Return float32 (tick_count, head_count) labels in head units."""
        labels = self.raw["labels"]
        columns = [
            np.broadcast_to(
                labels.get(head, 0 if HEAD_BY_NAME[head].kind == "bern" else 1), TICK_COUNT
            )
            for head in heads
        ]
        return np.column_stack(columns).astype(np.float32)


def make_episode(set_name: str, index: int, overrides: dict) -> Episode:
    """Return a zero-frame episode with the specified label values."""
    clock_s = np.arange(TICK_COUNT) * PERIOD_S
    raw = {
        "key": f"synthetic/{index}",
        "idx": index,
        "folder": "synthetic",
        "seen": np.zeros((TICK_COUNT, FRAME_SIZE), np.float32),
        "driver_idx": 0,
        "phys": [],
        "world": {"payload_kg": 0},
        "info": {"period_s": PERIOD_S, "mass_kg": ROBOT_MASS_KG},
        "labels": {"tick_s": PERIOD_S, **overrides},
    }
    return SyntheticEpisode(
        raw, set_name, clock_s, np.arange(TICK_COUNT), np.ones(TICK_COUNT, bool), -1, False
    )


class SyntheticSource(EpisodeSource):
    """Expose known episodes through the production streaming interface."""

    def __init__(self, episodes: list[Episode]) -> None:
        self.records = episodes
        self.directories = {"synthetic": Path("synthetic")}
        self.manifest = {"split_hash": "synthetic", "folders": self.directories}
        self._reset_counts()

    def episodes(
        self,
        sets: Collection[str],
        *,
        is_counting: bool = False,
        folders: Collection[str] | None = None,
        include_dropped: bool = False,
    ) -> Iterator[Episode]:
        """Yield the selected episodes with their known labels."""
        if is_counting:
            self._reset_counts()
        for episode in self.records:
            if folders is not None and episode.raw["folder"] not in folders:
                continue
            if is_counting:
                self._count(episode)
            if episode.set_name in sets:
                yield episode


def select_row(path: Path, **match: str) -> dict[str, str]:
    """Return the unique CSV row with the requested field values."""
    _, rows = read_rows(path)
    (row,) = [row for row in rows if all(row[name] == value for name, value in match.items())]
    return row


def suite_main(run) -> None:
    """Run one suite with a caller-supplied scratch directory."""
    out_dir = Path(sys.argv[1])
    for name, status, note in run(out_dir):
        print(status, name, note)
