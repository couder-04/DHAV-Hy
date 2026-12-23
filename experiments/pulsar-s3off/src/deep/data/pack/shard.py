"""Fill the memory-mapped arrays and finalize one pack shard."""

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from deep.data.episodes import file_sha256
from deep.data.pack.format import EPIS, ROWS, save_array


@dataclass(frozen=True)
class EpisodePosition:
    """Metadata stored alongside the row arrays for one episode."""

    key: str
    set_code: int
    driver_index: int
    seed: int | None
    period_s: float


class ShardWriter:
    """Write one shard with fixed row and episode counts."""

    def __init__(
        self,
        directory: Path,
        row_count: int,
        episode_count: int,
        world_column_count: int,
        *,
        truth_column_count: int | None = None,
    ) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.temporary_paths = {name: directory / f"{name}.tmp.npy" for name in ROWS}
        row_layout = (
            ROWS
            if truth_column_count is None
            else (ROWS | {"truth": ((truth_column_count,), np.float32)})
        )
        self.row_arrays = {
            name: np.lib.format.open_memmap(
                self.temporary_paths[name], mode="w+", dtype=dtype, shape=(row_count,) + shape
            )
            for name, (shape, dtype) in row_layout.items()
        }
        self.episode_arrays: dict[str, NDArray] = {
            "world": np.full((episode_count, world_column_count), np.nan)
        }
        for name, dtype in EPIS.items():
            array_count = episode_count + 1 if name == "epi_offsets" else episode_count
            self.episode_arrays[name] = np.zeros(array_count, dtype)
        self.keys: list[str] = []
        self.row_count = 0
        self.episode_count = 0

    def add(self, position: EpisodePosition, world_row: NDArray, rows: dict[str, NDArray]) -> None:
        """Append one episode's world row and tick arrays."""
        stop_row = self.row_count + len(rows["t"])
        for name, values in rows.items():
            self.row_arrays[name][self.row_count : stop_row] = values
        index = self.episode_count
        self.episode_arrays["world"][index] = world_row
        self.episode_arrays["epi_set"][index] = position.set_code
        self.episode_arrays["epi_driver"][index] = position.driver_index
        self.episode_arrays["epi_seed"][index] = -1 if position.seed is None else int(position.seed)
        self.episode_arrays["epi_period"][index] = position.period_s
        self.episode_arrays["epi_offsets"][index + 1] = stop_row
        self.keys.append(position.key)
        self.row_count = stop_row
        self.episode_count += 1

    def close(self, key_name: str, encode_key: Callable[[str], str]) -> dict[str, dict[str, str]]:
        """Commit array files and return their manifest entries."""
        files = {}
        for name in ROWS:
            self.row_arrays.pop(name).flush()
            os.replace(self.temporary_paths[name], self.directory / f"{name}.npy")
            files[name] = f"{name}.npy"
        for name, values in self.episode_arrays.items():
            save_array(self.directory / f"{name}.npy", values)
            files[name] = f"{name}.npy"
        keys = np.array([encode_key(key) for key in self.keys], dtype=np.str_)
        save_array(self.directory / f"{key_name}.npy", keys)
        files[key_name] = f"{key_name}.npy"
        return {
            name: dict(file=filename, sha256=file_sha256(self.directory / filename))
            for name, filename in files.items()
        }
