"""Stream the screen's raw episodes, supervised ticks and fitted scalers."""

import argparse
import json
import shlex
import sys
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass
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
from deep.training.raw_sets import RawEpisode, Scalers, fit_scalers
from deep.training.sources import packed_inputs
from deep.training.store import Store

DATA_ROOT = Path("${PULSAR_LOCAL}/data_s2/s2_32k")
PYTHON = "${PULSAR_LOCAL}/deep/.venv/bin/python"
SCREEN_HEADS = list(targets.DEFAULT_GUESSES)
STATS_HEADS = (
    SCREEN_HEADS
    + ["fall_h05", "fall_h10"]
    + ["grip_margin", "torque_headroom", "grip_bound", "motor_bound"]
)
ACTIVE_SETS = ("train", "val_fit", *PRED_SETS)
EXPECTED = {
    "val_score": {"episodes": 2102, "rows": 969563},
    "val_heldout": {"episodes": 3755, "rows": 1752465},
}
EXPECTED_TRAIN_EPISODES, EXPECTED_BLOWUPS = 16738, 81
SCREEN_HASH = "f3282695f7e9032e6c6df98c92c58319fd92c5c3a57a9b5e648e3eb164b267e3"


def arguments(description: str | None, *, parallel: bool = False) -> argparse.Namespace:
    """Parse common directory options and print the full-run command."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dirs", nargs="+", help="Collect folder names or paths")
    parser.add_argument("--split", type=Path, default=Path(__file__).with_name("split.json"))
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("out"))
    if parallel:
        parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(Path(__file__).resolve().parent):
        parser.error("--out must be inside the experiment directory")
    args.out.mkdir(parents=True, exist_ok=True)
    print(
        "Full run:",
        shlex.join([PYTHON, "-B", str(Path(sys.argv[0]).resolve())]),
        flush=True,
    )
    return args


@dataclass
class Episode:
    """One raw episode with the screen's float32 clock and supervision mask."""

    raw: dict[str, Any]
    set_name: str
    time_s: np.ndarray
    ticks: np.ndarray
    mask: np.ndarray
    cut: int
    blowup: bool

    def get_labels(self, heads: Collection[str]) -> np.ndarray:
        """Read labels on the full timeline before applying the mask.

        Returns
        -------
        ndarray
            Float32 labels in physical units with shape (ticks, heads).
            The columns follow the supplied head order.
        """
        return labels.labels(
            self.raw["truth"], list(heads), None, self.time_s, self.raw["world"]
        ).astype(np.float32)

    def trainer_record(self) -> dict[str, Any]:
        """Expose the packed trainer's fields used by the feature and store builders."""
        return {
            "frames": np.asarray(self.raw["seen"], np.float32),
            "key": self.raw["key"],
            "epi": self.raw["idx"],
            "t": self.time_s,
            "tick": self.ticks,
            "cut": self.cut,
            "events": np.empty((len(self.ticks), 0), np.float32),
        }


def make_episode(raw: dict[str, Any], set_name: str) -> Episode:
    """Run the pack cleaner on a one-episode view."""
    size = len(raw["t"])
    view = SimpleNamespace(offsets=np.array([0, size]))
    filters = EpisodeFilters.empty(cast("PackedView", view))
    stop, blowup, _ = episode_cut(raw["truth"])
    record = {**raw, "e": 0, "rows": (0, size), "act": raw["sent"]}
    bad_rows = filters.record(record, stop, is_blowup=blowup)
    mask = np.zeros(size, bool)
    mask[:stop] = ~bad_rows
    return Episode(
        raw,
        set_name,
        np.asarray(raw["t"], np.float32).astype(np.float64),
        np.arange(size),
        mask,
        int(filters.cut_ticks[0]),
        blowup,
    )


def scored_ticks(episode: Episode) -> np.ndarray:
    """Select the trainer's scored ticks through its prediction-row builder."""
    size = len(episode.ticks)
    meta = episode.trainer_record()
    empty = np.empty((size, 0), np.float32)
    store = SimpleNamespace(
        meta=[meta], lens=[size], sup=[episode.mask], Y_host=empty, off=[0, size]
    )
    rows: dict[str, list] = {name: [] for name in PREDICTION_FIELDS}
    add_episode_rows(rows, cast("Store", store), 0, dict.fromkeys(OUTPUT_HEADS, empty), stride=1)
    return rows["tick"][0]


class Source:
    """Resolve the screen split against one or more local collect directories."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.manifest = split.load_split(args.split)
        if self.manifest["split_hash"] != SCREEN_HASH:
            raise ValueError("split hash differs from screen job 812102")
        default_dirs = sorted(DATA_ROOT.glob("s2_collect_*_full"))
        paths = (
            [Path(path) for group in args.dirs for path in group.split(",")]
            if args.dirs
            else default_dirs
        )
        if not paths:
            raise ValueError("No collect folders found")
        paths = [
            DATA_ROOT / path if path.parent == Path(".") and not path.is_dir() else path
            for path in paths
        ]
        self.directories = dict(sorted(zip(keys.folder_names(paths), paths, strict=True)))
        folders = self.manifest["folders"]
        for name, directory in self.directories.items():
            if name not in folders or keys.fingerprint(directory) != folders[name]["fingerprint"]:
                raise ValueError(f"{directory} does not match its folder in the screen split")
        self.is_full = self.directories.keys() == folders.keys()
        self.counts = {name: {"episodes": 0, "rows": 0} for name in ACTIVE_SETS}
        self.dropped_blowups = 0

    def episodes(
        self,
        sets: Collection[str],
        *,
        count: bool = False,
        folders: Collection[str] | None = None,
        include_dropped: bool = False,
    ) -> Iterator[Episode]:
        """Yield cleaned episodes from selected sets; count once per independent pass."""
        for name, directory in self.directories.items():
            if folders is not None and name not in folders:
                continue
            for raw in keys.iter_episodes(directory, name):
                set_name = self.manifest["set_of"].get(raw["key"])
                if set_name not in sets and not (count and set_name in ACTIVE_SETS):
                    continue
                episode = make_episode(raw, set_name)
                if set_name == "train" and episode.blowup:
                    self.dropped_blowups += int(count)
                    if include_dropped and set_name in sets:
                        yield episode
                    continue
                if count and set_name in ACTIVE_SETS:
                    rows = (
                        len(scored_ticks(episode)) if set_name in PRED_SETS else episode.mask.sum()
                    )
                    self.counts[set_name]["episodes"] += 1
                    self.counts[set_name]["rows"] += int(rows)
                if set_name in sets:
                    yield episode

    def summary(self) -> dict[str, Any]:
        """Print observed counts and require the DONE.json counts on a full run."""
        print(json.dumps({"counts": self.counts, "dropped_blowup_train": self.dropped_blowups}))
        if self.is_full:
            actual = {name: self.counts[name] for name in EXPECTED}
            if (
                actual != EXPECTED
                or self.counts["train"]["episodes"] != EXPECTED_TRAIN_EPISODES
                or self.dropped_blowups != EXPECTED_BLOWUPS
            ):
                raise ValueError("local row and episode counts differ from screen DONE.json")
        return {
            "folders": list(self.directories),
            "split_hash": self.manifest["split_hash"],
            "counts": self.counts,
            "dropped_blowup_train": self.dropped_blowups,
            "screen_expected": {
                **EXPECTED,
                "train": {"episodes": EXPECTED_TRAIN_EPISODES},
                "dropped_blowup_train": EXPECTED_BLOWUPS,
            },
            "full_screen_counts_checked": self.is_full,
        }


def head_indices(heads: list[str], kind: str) -> list[int]:
    """Return positions of registry heads of the requested kind."""
    return [index for index, head in enumerate(heads) if targets.HEAD_BY_NAME[head].kind == kind]


def fit_screen_scalers(
    source: Source,
    heads: list[str],
    *,
    stride_counts: dict[str, int] | None = None,
    observe: Callable[[Episode, np.ndarray], None] | None = None,
) -> Scalers:
    """Fit the trainer's exact scaler routine using a lazy stream of train episodes."""
    build, names = packed_inputs({})

    def rows() -> Iterator[RawEpisode]:
        """Yield trainer-layout episode records and count optional stride-4 rows."""
        for episode in source.episodes(("train",), count=True):
            if stride_counts is not None:
                folder = episode.raw["folder"]
                stride_counts[folder] = stride_counts.get(folder, 0) + int(episode.mask[::4].sum())
            record = episode.trainer_record()
            inputs, fill = build(record)
            values = episode.get_labels(heads)
            if observe is not None:
                observe(episode, values)
            yield record, inputs, fill, values, episode.mask

    # The trainer annotates a list but uses a single forward iteration.
    return fit_scalers(
        cast(list[RawEpisode], rows()),
        np.arange(len(heads)),
        len(names),
        (head_indices(heads, "gauss"), head_indices(heads, "bern")),
    )
