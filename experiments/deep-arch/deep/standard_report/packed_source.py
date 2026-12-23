"""Adapt a main data pack to the report's episode stream."""

from collections.abc import Collection, Iterator
from pathlib import Path

import numpy as np

from deep.data.split import load_split
from deep.standard_report.episode_source import ACTIVE_SETS, Episode, EpisodeSource, SourceOptions
from deep.training.sources import PackedSource


class PackedEpisodeSource(EpisodeSource):
    """Stream the same cleaned data as the trainer, with the sealed set closed."""

    def __init__(self, pack_dir: Path, split_path: Path) -> None:
        self.pack_dir = pack_dir
        super().__init__(SourceOptions(split_path, ()))

    def __post_init__(self) -> None:
        """Read split assignments and initialize report counts."""
        self.manifest = load_split(self.options.split_path)
        self.directories = {name: self.pack_dir for name in sorted(self.manifest["folders"])}
        self.counts = {name: {"episodes": 0, "rows": 0} for name in ACTIVE_SETS}
        self._packed = None
        self._physics = None

    def __getstate__(self) -> dict:
        """Send pack paths to ridge workers so each process opens its own maps."""
        return {**self.__dict__, "_packed": None}

    @property
    def packed(self) -> PackedSource:
        """Open and clean the pack on first access."""
        if self._packed is None:
            self._packed = PackedSource(self.pack_dir, self.options.split_path)
            view = self._packed.view
            self._physics = [view.manifest["phys"].get(name, {}) for name in view.driver_names]
        return self._packed

    def _episode(self, index: int, set_name: str) -> Episode:
        packed = self.packed
        view = packed.view
        record = view.episode(index, names=("seen", "act", "truth", "t", "tick"))
        left, right = record["rows"]
        driver_index = view.driver_names.index(record["driver"])
        raw = dict(
            seen=record["seen"],
            sent=record["act"],
            truth=record["truth"],
            t=record["t"],
            world=record["world"],
            key=record["key"],
            folder=view.folder(index),
            phys=self._physics,
            driver=record["driver"],
            driver_idx=driver_index,
            idx=index,
            info={"period_s": record["period"]},
        )
        masks = packed.train_rows if set_name == "train" else packed.row_ok
        return Episode(
            raw,
            set_name,
            np.asarray(record["t"], np.float64),
            np.asarray(record["tick"], np.int64),
            masks[left:right],
            int(packed.cut[index]),
            bool(packed.blow[index]),
        )

    def episodes(
        self,
        sets: Collection[str],
        *,
        is_counting: bool = False,
        folders: Collection[str] | None = None,
        include_dropped: bool = False,
    ) -> Iterator[Episode]:
        """Yield requested episode records in folder and pack order."""
        if is_counting:
            self._reset_counts()
        view = self.packed.view
        for index in view.episode_indices:
            if folders is not None and view.folder(index) not in folders:
                continue
            set_name = view.set_of(index)
            if set_name not in sets and not is_counting:
                continue
            episode = self._episode(index, set_name)
            if set_name == "train" and episode.is_blowup:
                self.dropped_blowups += int(is_counting)
                if include_dropped and set_name in sets:
                    yield episode
                continue
            if is_counting:
                self._count(episode)
            if set_name in sets:
                yield episode
