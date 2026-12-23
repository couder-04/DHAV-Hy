"""Write episode arrays and manifests for the regular and sealed pack shards."""

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data import episodes, labels, split
from deep.data.pack.format import DERIVED_NAMES, PACK_VERSION, SEALED, SETTINGS, write_manifest
from deep.data.pack.shard import EpisodePosition, ShardWriter
from deep.data.pack.verify import verify
from deep.s0.parameters import WORLD_PARAMETER_NAMES
from deep.s2 import targets


@dataclass(frozen=True)
class _Source:
    """Collect material identified by the split's folder name."""

    directory: str | Path
    name: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class _ShardSizes:
    """Episode and row counts established before opening memory maps."""

    sizes: dict[str, list[int]]
    counts: dict[str, dict[str, int]]
    heldout_driver: str


def derived(truth: NDArray, time_s: NDArray, world: Mapping[str, Any]) -> NDArray:
    """Return derived labels of shape (tick_count, 3) in float64."""
    return labels.labels(truth, DERIVED_NAMES, time_s=time_s, world=world)


def _sources(directories: Sequence[str | Path], partition: dict[str, Any]) -> list[_Source]:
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
        sources.append(_Source(directory, name, split.folder_meta(directory)))
    missing = sorted(set(folders) - {source.name for source in sources})
    if missing:
        raise ValueError(f"split folders not given: {missing}")
    return sources


def _sizes(sources: Sequence[_Source], partition: dict[str, Any]) -> _ShardSizes:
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
    return _ShardSizes(sizes, counts, partition["heldout_driver"])


def _driver_names(sources: Sequence[_Source]) -> list[str]:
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


def _world_columns(sources: Sequence[_Source]) -> list[str]:
    extra_columns = sorted(
        {name for source in sources for name in source.metadata["world_names"]}
        - set(WORLD_PARAMETER_NAMES)
    )
    return [*WORLD_PARAMETER_NAMES, *extra_columns, "driver_local"]


def _push_counts(sources: Sequence[_Source]) -> dict[str, int]:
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


def _append_episode(
    writer: ShardWriter,
    episode: dict[str, Any],
    position: EpisodePosition,
    world_columns: Sequence[str],
) -> None:
    truth, time_s = episode["truth"], episode["t"]
    event_values, _ = labels.event_tags(truth, time_s)
    rows = dict(
        seen=episode["seen"],
        clean=episode["clean"],
        truth=truth,
        act=episode["sent"],
        t=time_s,
        tick=np.arange(len(time_s)),
        events=event_values,
        derived=derived(truth, time_s, episode["world"]),
    )
    # Index the stored row by its declared names, as the old packer did: a worlds.npz row
    # shorter than its names raises IndexError here instead of being padded with NaN.
    column_by_name = {name: index for index, name in enumerate(episode["world_names"])}
    stored_row = episode["world_row"]
    world_row = np.array(
        [
            stored_row[column_by_name[name]] if name in column_by_name else np.nan
            for name in world_columns
        ]
    )
    world_row[world_columns.index("driver")] = position.driver_index
    world_row[world_columns.index("driver_local")] = episode["driver_idx"]
    writer.add(position, world_row, rows)


@dataclass(frozen=True)
class _PackLayout:
    """Driver and world column order shared by the main and sealed shards."""

    world_columns: list[str]
    driver_names: list[str]


def _fill_shards(
    shards: Mapping[str, ShardWriter],
    sources: Sequence[_Source],
    partition: dict[str, Any],
    layout: _PackLayout,
) -> dict[str, Any]:
    driver_indices = {name: index for index, name in enumerate(layout.driver_names)}
    set_codes = {name: index for index, name in enumerate(split.SETS)}
    physics = {}
    for source in sources:
        for episode in split.iter_episodes(source.directory, source.name, fm=source.metadata):
            set_name = split.set_of(partition, episode["key"])
            if set_name == "excluded":
                continue
            for index, calibration in enumerate(episode["phys"]):
                name = split.driver_name(source.metadata, index)
                if name in physics and physics[name] != calibration:
                    raise ValueError(
                        f"{episode['key']}: physics constants of driver {name} "
                        "differ from an earlier part"
                    )
                physics[name] = calibration
            if set_name is None:
                raise KeyError(set_name)
            is_test = set_name == "test"
            position = EpisodePosition(
                key=episode["key"],
                set_code=-1 if is_test else set_codes[set_name],
                driver_index=driver_indices[episode["driver"]],
                seed=episode["seed"],
                period_s=float(episode["info"].get("period_s", np.nan)),
            )
            _append_episode(
                shards["test" if is_test else "main"], episode, position, layout.world_columns
            )
    return physics


def _common_manifest(
    sources: Sequence[_Source],
    partition: dict[str, Any],
    layout: _PackLayout,
    physics: dict[str, Any],
) -> dict[str, Any]:
    return dict(
        pack_version=PACK_VERSION,
        loader_version=episodes.LOADER_VERSION,
        split_hash=partition["split_hash"],
        split_version=partition["version"],
        truth_names=list(targets.RECORDED_HEAD_NAMES),
        event_names=list(labels.EVENT_NAMES),
        derived_names=list(DERIVED_NAMES),
        world_names=layout.world_columns,
        driver_names=layout.driver_names,
        phys={name: physics[name] for name in sorted(physics)},
        folders={
            source.name: partition["folders"][source.name]["fingerprint"] for source in sources
        },
        folder_settings={
            source.name: {name: source.metadata["args"].get(name) for name in SETTINGS}
            for source in sources
        },
    )


class PackWriter:
    """Build an episode pack from collect folders and a grouped split."""

    def __init__(
        self,
        directories: Sequence[str | Path],
        split_path: str | Path,
        output_directory: str | Path,
        *,
        sealed_directory: str | Path | None = None,
    ) -> None:
        self.directories = directories
        self.split_path = split_path
        self.output_directory = Path(output_directory)
        self.sealed_directory = (
            Path(sealed_directory) if sealed_directory else self.output_directory / SEALED
        )

    def _existing(self, path: Path) -> dict[str, Any]:
        with path.open(encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
        partition = split.load_split(self.split_path)
        if (
            manifest.get("split_hash") != partition["split_hash"]
            or manifest.get("loader_version") != episodes.LOADER_VERSION
        ):
            raise ValueError(
                f"{self.output_directory} holds a pack of another split or loader version: "
                "not overwritten"
            )
        verify(self.output_directory, manifest)
        return manifest

    def write(self) -> dict[str, Any]:
        """Write both shards, or verify and return an existing complete pack."""
        manifest_path = self.output_directory / "manifest.json"
        if manifest_path.exists():
            return self._existing(manifest_path)
        partition = split.load_split(self.split_path)
        sources = _sources(self.directories, partition)
        layout = _PackLayout(_world_columns(sources), _driver_names(sources))
        sizing = _sizes(sources, partition)
        shards = {}
        for name, directory in (("main", self.output_directory), ("test", self.sealed_directory)):
            row_count, episode_count = sizing.sizes[name]
            shards[name] = ShardWriter(
                directory, row_count, episode_count, len(layout.world_columns)
            )
        physics = _fill_shards(shards, sources, partition, layout)
        for name, writer in shards.items():
            if [writer.row_count, writer.episode_count] != sizing.sizes[name]:
                raise RuntimeError(
                    f"{name}: pass 2 wrote {writer.row_count} rows / "
                    f"{writer.episode_count} episodes, "
                    f"pass 1 counted {sizing.sizes[name]}"
                )
        common = _common_manifest(sources, partition, layout, physics)
        return self._finalize(shards, common, sizing, _push_counts(sources))

    def _finalize(
        self,
        shards: Mapping[str, ShardWriter],
        common: dict[str, Any],
        sizing: _ShardSizes,
        push_counts: dict[str, int],
    ) -> dict[str, Any]:
        sealed_path = self.sealed_directory / "manifest.json"
        sealed = dict(
            common,
            shard="test_sealed",
            files=shards["test"].close("epi_key_sha256", split.key_hash),
            rows=sizing.sizes["test"][0],
            episodes=sizing.sizes["test"][1],
            note="sealed: job 1 never opens this folder; keys are SHA-256 of the split keys",
        )
        write_manifest(sealed_path, sealed)
        manifest = dict(
            common,
            shard="main",
            files=shards["main"].close("epi_key", str),
            rows=sizing.sizes["main"][0],
            episodes=sizing.sizes["main"][1],
            sets=list(split.SETS),
            counts=sizing.counts,
            heldout_driver=sizing.heldout_driver,
            push_counts_all_worlds=push_counts,
            sealed=dict(
                dir=os.path.relpath(self.sealed_directory, self.output_directory),
                manifest_sha256=episodes.file_sha256(sealed_path),
            ),
        )
        write_manifest(self.output_directory / "manifest.json", manifest)
        return manifest
