"""Read selected non-sealed sets through memory-mapped pack arrays."""

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data.episodes import Data
from deep.data.pack.format import ROWS
from deep.data.pack.verify import verify
from deep.data.split.builder import SETS

EPISODE_ARRAYS = ("seen", "clean", "truth", "act", "t", "tick", "events", "derived")


class PackedView:
    """Read chosen episode sets in pack order."""

    def __init__(
        self,
        directory: str | Path,
        manifest: dict[str, Any],
        sets: Sequence[str],
        arrays: dict[str, NDArray],
    ) -> None:
        self.directory = Path(directory)
        self.manifest = manifest
        self.sets = tuple(sets)
        self.arrays = arrays
        self.offsets = arrays["epi_offsets"]
        self.keys = [str(key) for key in arrays["epi_key"]]
        set_codes = [SETS.index(set_name) for set_name in self.sets]
        self.episode_indices = np.flatnonzero(np.isin(arrays["epi_set"], set_codes))
        self.world_names: list[str] = manifest["world_names"]
        self.driver_names: list[str] = manifest["driver_names"]

    def __len__(self) -> int:
        """Return the number of selected episodes."""
        return len(self.episode_indices)

    @property
    def row_count(self) -> int:
        """Count the rows of selected episodes."""
        selected = self.episode_indices
        return int((self.offsets[selected + 1] - self.offsets[selected]).sum())

    def folder(self, episode_index: int | np.integer) -> str:
        """Find the collect folder name stored in an episode key."""
        return self.keys[episode_index].rsplit("/", 2)[0]

    def set_of(self, episode_index: int | np.integer) -> str:
        """Return the split set for a packed episode index."""
        return SETS[int(self.arrays["epi_set"][episode_index])]

    def world(self, episode_index: int | np.integer) -> dict[str, np.float64]:
        """Return the episode's physical parameters in world-table order."""
        return dict(zip(self.world_names, self.arrays["world"][episode_index], strict=False))

    def driver(self, episode_index: int | np.integer) -> str:
        """Return the episode's driver name."""
        return self.driver_names[int(self.arrays["epi_driver"][episode_index])]

    def episode(
        self, episode_index: int | np.integer, names: Sequence[str] = EPISODE_ARRAYS
    ) -> dict[str, Any]:
        """Read an episode's metadata and memory-mapped row slices.

        Returns
        -------
        dict
            Requested arrays of shape (tick_count, ...) in pack dtype and
            units, plus split, driver, world, period in seconds and the
            half-open packed row range.
        """
        start_row = int(self.offsets[episode_index])
        stop_row = int(self.offsets[episode_index + 1])
        result: dict[str, Any] = {name: self.arrays[name][start_row:stop_row] for name in names}
        result.update(
            e=int(episode_index),
            key=self.keys[episode_index],
            set=self.set_of(episode_index),
            driver=self.driver(episode_index),
            world=self.world(episode_index),
            seed=int(self.arrays["epi_seed"][episode_index]),
            period=float(self.arrays["epi_period"][episode_index]),
            rows=(start_row, stop_row),
        )
        return result

    def episodes(self, names: Sequence[str] = EPISODE_ARRAYS) -> Iterator[dict[str, Any]]:
        """Yield episode records for the selected sets in pack order."""
        for episode_index in self.episode_indices:
            yield self.episode(episode_index, names)

    def row_mask(self) -> NDArray[np.bool_]:
        """Mark selected rows in a boolean array of shape (packed_row_count,)."""
        mask = np.zeros(int(self.offsets[-1]), bool)
        for episode_index in self.episode_indices:
            mask[self.offsets[episode_index] : self.offsets[episode_index + 1]] = True
        return mask

    def rows(self, name: str) -> NDArray:
        """Copy the selected rows of an array in its stored dtype and shape."""
        array = self.arrays[name]
        parts = [
            array[self.offsets[index] : self.offsets[index + 1]] for index in self.episode_indices
        ]
        return np.concatenate(parts) if parts else np.zeros((0,) + array.shape[1:], array.dtype)

    def row_episode(self) -> NDArray[np.intp]:
        """Return one integer packed episode index per selected row."""
        selected = self.episode_indices
        tick_counts = self.offsets[selected + 1] - self.offsets[selected]
        return np.repeat(selected, tick_counts)

    def to_data(self) -> Data:
        """Copy the selected rows into a Data record for feature builders."""
        driver_indices = {name: index for index, name in enumerate(self.driver_names)}
        calibration = {driver_indices[name]: value for name, value in self.manifest["phys"].items()}
        return Data(
            seen=self.rows("seen"),
            clean=self.rows("clean"),
            sent=self.rows("act"),
            truth=self.rows("truth"),
            t=self.rows("t"),
            epi=self.row_episode(),
            worlds=np.asarray(self.arrays["world"][self.episode_indices]),
            world_names=list(self.world_names),
            world_epi=self.episode_indices.copy(),
            phys=calibration,
            digest=self.manifest["files"]["seen"]["sha256"][:16],
        )


def open_packed(
    directory: str | Path, sets: str | Sequence[str] = SETS, *, verify_hashes: bool = True
) -> PackedView:
    """Open and optionally verify the main shard for the requested sets."""
    requested = (sets,) if isinstance(sets, str) else tuple(sets)
    unknown = [set_name for set_name in requested if set_name not in SETS]
    if unknown:
        raise ValueError(f"open_packed opens only {SETS}; asked for {unknown} (test stays sealed)")
    directory = Path(directory)
    with (directory / "manifest.json").open(encoding="utf-8") as manifest_file:
        manifest = json.load(manifest_file)
    if manifest.get("shard") != "main":
        raise ValueError(f"{directory} is not a main pack shard ({manifest.get('shard')})")
    if verify_hashes:
        verify(directory, manifest)
    arrays = {
        name: np.load(
            directory / entry["file"], mmap_mode="r" if name in ROWS else None, allow_pickle=False
        )
        for name, entry in manifest["files"].items()
    }
    return PackedView(directory, manifest, requested, arrays)
