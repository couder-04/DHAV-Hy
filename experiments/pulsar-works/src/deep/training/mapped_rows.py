"""Scratch-backed arrays for preparation without a full in-memory copy."""

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from deep.training.raw_sets import RawEpisode


def spill_episodes(path: Path, episodes: Iterator["RawEpisode"]) -> list["RawEpisode"]:
    """Write episode arrays sequentially and return views of a single byte mapping."""
    records = []
    with path.open("wb") as stream:
        for episode, *arrays in episodes:
            metadata = {
                name: value
                for name, value in episode.items()
                if name not in ("frames", "truth", "ok")
            }
            locations = []
            for array in arrays:
                locations.append((array.shape, array.dtype, stream.tell()))
                array.tofile(stream)
            records.append((metadata, locations))
    if not records:
        return []
    mapped = np.memmap(path, dtype=np.uint8, mode="r") if path.stat().st_size else bytearray()
    return [
        (
            metadata,
            *(np.ndarray(shape, dtype, mapped, offset) for shape, dtype, offset in locations),
        )
        for metadata, locations in records
    ]


def flat_array(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """Allocate writable float32 rows in a file, with at least one padding row."""
    if not all(shape):
        return np.empty(shape, np.float32)
    return np.memmap(path, dtype=np.float32, mode="w+", shape=shape)
