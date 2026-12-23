"""Stream raw collect episodes with the trainer's clock, cleaning mask and scored ticks."""

from collections.abc import Collection, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np

from deep.data import labels, split
from deep.data.cleaning.filters import EpisodeFilters
from deep.data.cleaning.rules import episode_cut
from deep.data.pack.view import PackedView
from deep.data.split import keys
from deep.s2 import targets
from deep.training.prediction import OUTPUT_HEADS, PRED_SETS, PREDICTION_FIELDS, add_episode_rows
from deep.training.store import Store

FIT_SET = "val_fit"
ACTIVE_SETS = ("train", FIT_SET, *PRED_SETS)
SCREEN_HEADS = list(targets.DEFAULT_GUESSES)


@dataclass
class Episode:
    """One raw episode with the screen's float32 clock and supervision mask.

    Attributes
    ----------
    raw : dict
        Collect record (``seen``, ``truth``, ``sent``, ``t``, ``world``, ``key``, ...).
    set_name : str
        Split set of the episode key.
    time_s : ndarray
        Float64 (tick_count,) clock in seconds, rounded through float32 like the trainer.
    tick_indices : ndarray
        Int (tick_count,) tick index 0..tick_count-1.
    is_supervised : ndarray
        Bool (tick_count,) supervision mask after the cleaning cut.
    cut_tick : int
        Cleaning cut tick, -1 when the episode is not cut.
    is_blowup : bool
        Whether the cleaning rule marks the episode as a blow-up.
    """

    raw: dict[str, Any]
    set_name: str
    time_s: np.ndarray
    tick_indices: np.ndarray
    is_supervised: np.ndarray
    cut_tick: int
    is_blowup: bool

    @property
    def key(self) -> str:
        """Return the episode key."""
        return self.raw["key"]

    def get_labels(self, heads: Collection[str], modes: object = None) -> np.ndarray:
        """Return float32 labels (tick_count, head_count) in physical units, NaN if missing."""
        return labels.labels(
            self.raw["truth"], list(heads), modes, self.time_s, self.raw["world"]
        ).astype(np.float32)

    def trainer_record(self) -> dict[str, Any]:
        """Expose the packed trainer's episode fields used by the input builders."""
        return {
            "frames": np.asarray(self.raw["seen"], np.float32),
            "key": self.raw["key"],
            "epi": self.raw["idx"],
            "t": self.time_s,
            "tick": self.tick_indices,
            "cut": self.cut_tick,
            "events": np.empty((len(self.tick_indices), 0), np.float32),
        }


def make_episode(raw: dict[str, Any], set_name: str) -> Episode:
    """Run the pack cleaner on a one-episode view."""
    tick_count = len(raw["t"])
    view = SimpleNamespace(offsets=np.array([0, tick_count]))
    filters = EpisodeFilters.empty(cast("PackedView", view))
    stop_tick, is_blowup, _ = episode_cut(raw["truth"])
    record = {**raw, "e": 0, "rows": (0, tick_count), "act": raw["sent"]}
    bad_rows = filters.record(record, stop_tick, is_blowup=is_blowup)
    is_supervised = np.zeros(tick_count, bool)
    is_supervised[:stop_tick] = ~bad_rows
    return Episode(
        raw,
        set_name,
        np.asarray(raw["t"], np.float32).astype(np.float64),
        np.arange(tick_count),
        is_supervised,
        int(filters.cut_ticks[0]),
        is_blowup,
    )


def scored_ticks(episode: Episode) -> np.ndarray:
    """Return the int tick indices the trainer's prediction-row builder scores."""
    tick_count = len(episode.tick_indices)
    empty = np.empty((tick_count, 0), np.float32)
    store = SimpleNamespace(
        meta=[episode.trainer_record()],
        lens=[tick_count],
        sup=[episode.is_supervised],
        Y_host=empty,
        off=[0, tick_count],
    )
    rows: dict[str, list] = {name: [] for name in PREDICTION_FIELDS}
    add_episode_rows(rows, cast("Store", store), 0, dict.fromkeys(OUTPUT_HEADS, empty), stride=1)
    return rows["tick"][0]


def head_indices(heads: list[str], kind: str) -> list[int]:
    """Return positions of registry heads of the requested kind (``gauss`` or ``bern``)."""
    return [
        index
        for index, head in enumerate(heads)
        if targets.HEAD_BY_NAME_WITH_OPTIONAL[head].kind == kind
    ]


@dataclass(frozen=True)
class SourceOptions:
    """Where the episodes come from.

    Attributes
    ----------
    split_path : Path
        Split manifest (``split.json``).
    folder_paths : tuple of Path
        Collect folders to read; a subset gives a partial (smoke) report.
    expected_split_hash : str or None
        Required ``split_hash`` of the manifest; None skips the check.
    """

    split_path: Path
    folder_paths: tuple[Path, ...]
    expected_split_hash: str | None = None


@dataclass
class EpisodeSource:
    """Resolve a split against local collect folders and stream cleaned episodes."""

    options: SourceOptions
    manifest: dict[str, Any] = field(init=False)
    directories: dict[str, Path] = field(init=False)
    counts: dict[str, dict[str, int]] = field(init=False)
    dropped_blowups: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        """Load the split, check its hash and resolve every listed folder."""
        self.manifest = split.load_split(self.options.split_path)
        expected_hash = self.options.expected_split_hash
        if expected_hash is not None and self.manifest["split_hash"] != expected_hash:
            raise ValueError(f"{self.options.split_path}: split hash differs from {expected_hash}")
        if not self.options.folder_paths:
            raise ValueError("No collect folders given")
        paths = list(self.options.folder_paths)
        self.directories = dict(sorted(zip(keys.folder_names(paths), paths, strict=True)))
        folders = self.manifest["folders"]
        for name, directory in self.directories.items():
            if name not in folders or keys.fingerprint(directory) != folders[name]["fingerprint"]:
                raise ValueError(f"{directory} does not match its folder in the split")
        self.counts = {name: {"episodes": 0, "rows": 0} for name in ACTIVE_SETS}

    @property
    def is_full(self) -> bool:
        """Whether every split folder is present."""
        return self.directories.keys() == self.manifest["folders"].keys()

    def episodes(
        self,
        sets: Collection[str],
        *,
        is_counting: bool = False,
        folders: Collection[str] | None = None,
        include_dropped: bool = False,
    ) -> Iterator[Episode]:
        """Yield cleaned episodes of the selected sets; count once per independent pass."""
        if is_counting:
            self._reset_counts()
        for name, directory in self.directories.items():
            if folders is not None and name not in folders:
                continue
            for raw in keys.iter_episodes(directory, name):
                set_name = self.manifest["set_of"].get(raw["key"])
                if set_name not in sets and not (is_counting and set_name in ACTIVE_SETS):
                    continue
                episode = make_episode(raw, set_name)
                if set_name == "train" and episode.is_blowup:
                    self.dropped_blowups += int(is_counting)
                    if include_dropped and set_name in sets:
                        yield episode
                    continue
                if is_counting and set_name in ACTIVE_SETS:
                    self._count(episode)
                if set_name in sets:
                    yield episode

    def _reset_counts(self) -> None:
        self.counts = {name: {"episodes": 0, "rows": 0} for name in ACTIVE_SETS}
        self.dropped_blowups = 0

    def _count(self, episode: Episode) -> None:
        if episode.set_name in PRED_SETS:
            row_count = len(scored_ticks(episode))
        else:
            row_count = int(episode.is_supervised.sum())
        self.counts[episode.set_name]["episodes"] += 1
        self.counts[episode.set_name]["rows"] += row_count

    def summary(self) -> dict[str, Any]:
        """Return the observed counts for a table's summary JSON."""
        return {
            "folders": list(self.directories),
            "split_hash": self.manifest["split_hash"],
            "counts": self.counts,
            "dropped_blowup_train": self.dropped_blowups,
            "full_split": self.is_full,
        }


def collect_folders(data_root: Path, names: Collection[str] | None = None) -> tuple[Path, ...]:
    """Return ``s2_collect_*_full`` folders under ``data_root``, or the named ones."""
    if names:
        return tuple(
            Path(name) if Path(name).is_dir() else data_root / name for name in sorted(names)
        )
    return tuple(sorted(data_root.glob("s2_collect_*_full")))
