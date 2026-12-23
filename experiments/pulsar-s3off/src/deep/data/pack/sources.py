"""Validate collect sources and measure the layout of the two pack shards."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deep.data import split
from deep.s0.parameters import WORLD_PARAMETER_NAMES


@dataclass(frozen=True)
class CollectSource:
    """Collect material identified by the split's folder name."""

    directory: str | Path
    name: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class ShardSizes:
    """Episode and row counts established before opening memory maps."""

    sizes: dict[str, list[int]]
    counts: dict[str, dict[str, int]]
    heldout_driver: str
    heldout_drivers: list[str] | None = None


def collect_sources(
    directories: Sequence[str | Path], partition: dict[str, Any]
) -> list[CollectSource]:
    """Validate collect folders against the split and read their metadata."""
    names = split.folder_names(directories)
    sources = []
    folders = partition["folders"]
    for directory, name in sorted(zip(directories, names, strict=False), key=lambda pair: pair[1]):
        if name not in folders:
            raise ValueError(
                f"{directory} (key name {name}) is not in the split; "
                f"split folders: {sorted(folders)}"
            )
        fingerprint = split.fingerprint(directory)
        if fingerprint != folders[name]["fingerprint"]:
            raise ValueError(
                f"{directory}: collect.json / worlds.npz differ from the split's "
                f"(fingerprint {fingerprint[:12]})"
            )
        sources.append(CollectSource(directory, name, split.folder_meta(directory)))
    missing = sorted(set(folders) - {source.name for source in sources})
    if missing:
        raise ValueError(f"split folders not given: {missing}")
    return sources


def shard_sizes(sources: Sequence[CollectSource], partition: dict[str, Any]) -> ShardSizes:
    """Count the episode and tick rows assigned to each shard."""
    sizes = {"main": [0, 0], "test": [0, 0]}
    counts = {name: dict(episodes=0, rows=0) for name in (*split.SETS, "test", "excluded")}
    for source in sources:
        for episode in split.iter_episodes(
            source.directory, source.name, arrays=(), fm=source.metadata
        ):
            set_name = split.set_of(partition, episode["key"])
            if set_name is None:
                raise ValueError(
                    f"{episode['key']} is in no set of the split (data changed after the split?)"
                )
            row_count = len(episode["t"])
            counts[set_name]["episodes"] += 1
            counts[set_name]["rows"] += row_count
            if set_name != "excluded":
                shard_size = sizes["test" if set_name == "test" else "main"]
                shard_size[0] += row_count
                shard_size[1] += 1
    expected = {name: len(keys) for name, keys in partition["sets"].items()}
    measured = {name: counts[name]["episodes"] for name in split.SETS}
    test_count = counts["test"]["episodes"]
    if expected != measured or test_count != partition["test"]["n"]:
        raise ValueError(
            f"episodes per set differ from the split: {measured} + test {test_count} vs "
            f"{expected} + test {partition['test']['n']}"
        )
    return ShardSizes(sizes, counts, partition["heldout_driver"], partition.get("heldout_drivers"))


def driver_names(sources: Sequence[CollectSource]) -> list[str]:
    """Find the driver names across folders."""
    names = set()
    for source in sources:
        metadata = source.metadata
        driver_column = metadata["world_names"].index("driver")
        names.update(metadata["drivers"])
        names.update(
            split.driver_name(metadata, int(index))
            for index in np.unique(metadata["worlds"][:, driver_column])
        )
    return sorted(names)


def world_columns(sources: Sequence[CollectSource]) -> list[str]:
    """Find the world columns present across folders."""
    extra_columns = sorted(
        {name for source in sources for name in source.metadata["world_names"]}
        - set(WORLD_PARAMETER_NAMES)
    )
    return [*WORLD_PARAMETER_NAMES, *extra_columns, "driver_local"]


def push_counts(sources: Sequence[CollectSource]) -> dict[str, int]:
    """Count scheduled and kicked pushes in the world tables."""
    worlds = []
    for source in sources:
        metadata = source.metadata
        values, names = metadata["worlds"], metadata["world_names"]
        worlds.append(
            np.stack(
                [
                    values[:, names.index(name)] if name in names else np.full(len(values), np.nan)
                    for name in WORLD_PARAMETER_NAMES
                ],
                axis=1,
            )
        )
    table = np.concatenate(worlds) if worlds else np.zeros((0, 0))
    names = list(WORLD_PARAMETER_NAMES)
    push_count = table[:, names.index("push_count")] if len(table) else np.zeros(0)
    push_strength = table[:, names.index("push_dv")] if len(table) else np.zeros(0)
    start_kind = table[:, names.index("start")] if len(table) else np.zeros(0)
    return dict(
        worlds=int(len(table)),
        push_count_gt0=int((push_count > 0).sum()),
        push_count_gt0_dv_gt0=int(((push_count > 0) & (push_strength > 0)).sum()),
        kicked_start=int((start_kind == 3).sum()),
    )
