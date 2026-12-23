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
from deep.data.pack.label_fix import OfflineLabels, PackLabelFix, load_label_fix
from deep.data.pack.shard import EpisodePosition, ShardWriter
from deep.data.pack.sources import (
    CollectSource,
    ShardSizes,
    collect_sources,
    driver_names,
    push_counts,
    shard_sizes,
    world_columns,
)
from deep.data.pack.verify import verify
from deep.s2 import targets
from deep.s2.targets.heads import EXTENDED_HEAD_NAMES, canonical_truth_names


def derived(truth: NDArray, time_s: NDArray, world: Mapping[str, Any]) -> NDArray:
    """Return derived labels of shape (tick_count, 3) in float64."""
    return labels.labels(truth, DERIVED_NAMES, time_s=time_s, world=world)


def _append_episode(
    writer: ShardWriter,
    episode: dict[str, Any],
    position: EpisodePosition,
    world_columns: Sequence[str],
) -> None:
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
    truth, time_s = episode["truth"], episode["t"]
    width = writer.row_arrays["truth"].shape[1]
    if truth.shape[1] < width:
        truth = np.pad(truth, ((0, 0), (0, width - truth.shape[1])), constant_values=np.nan)
    legacy_drop_column = targets.RECORDED_COLUMN_BY_NAME["drop_recent_v3"]
    if legacy_drop_column < width and not np.isfinite(truth[:, legacy_drop_column]).any():
        truth = truth.copy()
        truth[:, legacy_drop_column] = truth[:, targets.RECORDED_COLUMN_BY_NAME["drop_recent"]]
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
    world_row[world_columns.index("driver")] = position.driver_index
    world_row[world_columns.index("driver_local")] = episode["driver_idx"]
    writer.add(position, world_row, rows)


@dataclass(frozen=True)
class _PackLayout:
    """Driver and world column order shared by the main and sealed shards."""

    world_columns: list[str]
    driver_names: list[str]
    truth_names: list[str]
    offline_labels: OfflineLabels | None = None


def _fill_shards(
    shards: Mapping[str, ShardWriter],
    sources: Sequence[CollectSource],
    partition: dict[str, Any],
    layout: _PackLayout,
    label_fix: PackLabelFix | None,
) -> dict[str, Any]:
    driver_indices = {name: index for index, name in enumerate(layout.driver_names)}
    set_codes = {name: index for index, name in enumerate(split.SETS)}
    physics = {}
    for source in sources:
        for episode in split.iter_episodes(source.directory, source.name, fm=source.metadata):
            set_name = split.set_of(partition, episode["key"])
            if set_name == "excluded":
                continue
            if label_fix is not None:
                label_fix.apply(episode)
            if layout.offline_labels is not None:
                episode["truth"] = layout.offline_labels.apply(
                    episode["truth"], episode["t"], len(layout.truth_names)
                )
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
    sources: Sequence[CollectSource],
    partition: dict[str, Any],
    layout: _PackLayout,
    physics: dict[str, Any],
) -> dict[str, Any]:
    offline = (
        {}
        if layout.offline_labels is None
        else {"offline_labels": layout.offline_labels.metadata()}
    )
    return offline | dict(
        pack_version=PACK_VERSION,
        loader_version=episodes.LOADER_VERSION,
        split_hash=partition["split_hash"],
        split_version=partition["version"],
        truth_names=layout.truth_names,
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

    def __init__(  # noqa: PLR0913 (keyword-only options; existing callers pass label_fix)
        self,
        directories: Sequence[str | Path],
        split_path: str | Path,
        output_directory: str | Path,
        *,
        sealed_directory: str | Path | None = None,
        label_fix: str | Path | None = None,
        offline_labels: Sequence[str] = (),
    ) -> None:
        self.directories = directories
        self.offline_labels = OfflineLabels(offline_labels) if offline_labels else None
        self.split_path = split_path
        self.label_fix_path = label_fix
        self.output_directory = Path(output_directory)
        self.sealed_directory = (
            Path(sealed_directory) if sealed_directory else self.output_directory / SEALED
        )

    def _existing(
        self, path: Path, partition: dict[str, Any], label_fix: PackLabelFix | None
    ) -> dict[str, Any]:
        with path.open(encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
        if (
            manifest.get("split_hash") != partition["split_hash"]
            or manifest.get("loader_version") != episodes.LOADER_VERSION
        ):
            raise ValueError(
                f"{self.output_directory} holds a pack of another split or loader version: "
                "not overwritten"
            )
        expected_sha256 = label_fix.sha256 if label_fix is not None else None
        if manifest.get("label_fix", {}).get("sha256") != expected_sha256:
            raise ValueError(f"{self.output_directory} holds a pack with a different label fix")
        expected_offline = self.offline_labels.metadata() if self.offline_labels else None
        if manifest.get("offline_labels") != expected_offline:
            raise ValueError(f"{self.output_directory} holds a pack with other offline labels")
        verify(self.output_directory, manifest)
        return manifest

    def write(self) -> dict[str, Any]:
        """Write both shards, or verify and return an existing complete pack."""
        manifest_path = self.output_directory / "manifest.json"
        partition = split.load_split(self.split_path)
        label_fix = (
            load_label_fix(self.label_fix_path, partition)
            if self.label_fix_path is not None
            else None
        )
        if manifest_path.exists():
            return self._existing(manifest_path, partition, label_fix)
        sources = collect_sources(self.directories, partition)
        truth_names = canonical_truth_names(
            [name for source in sources for name in source.metadata["truth_names"]]
        )
        if self.offline_labels is not None:
            truth_names = list(EXTENDED_HEAD_NAMES)  # the rebuilt columns need the full width
        layout = _PackLayout(
            world_columns(sources), driver_names(sources), truth_names, self.offline_labels
        )
        sizing = shard_sizes(sources, partition)
        shards = {}
        for name, directory in (("main", self.output_directory), ("test", self.sealed_directory)):
            row_count, episode_count = sizing.sizes[name]
            shards[name] = ShardWriter(
                directory,
                row_count,
                episode_count,
                len(layout.world_columns),
                truth_column_count=len(layout.truth_names),
            )
        physics = _fill_shards(shards, sources, partition, layout, label_fix)
        for name, writer in shards.items():
            if [writer.row_count, writer.episode_count] != sizing.sizes[name]:
                raise RuntimeError(
                    f"{name}: pass 2 wrote {writer.row_count} rows / "
                    f"{writer.episode_count} episodes, "
                    f"pass 1 counted {sizing.sizes[name]}"
                )
        common = _common_manifest(sources, partition, layout, physics)
        common_by_shard = {
            name: (
                dict(common, label_fix=label_fix.metadata(writer.keys))
                if label_fix is not None
                else common
            )
            for name, writer in shards.items()
        }
        return self._finalize(shards, common_by_shard, sizing, push_counts(sources))

    def _finalize(
        self,
        shards: Mapping[str, ShardWriter],
        common_by_shard: Mapping[str, dict[str, Any]],
        sizing: ShardSizes,
        world_push_counts: dict[str, int],
    ) -> dict[str, Any]:
        sealed_path = self.sealed_directory / "manifest.json"
        sealed = dict(
            common_by_shard["test"],
            shard="test_sealed",
            files=shards["test"].close("epi_key_sha256", split.key_hash),
            rows=sizing.sizes["test"][0],
            episodes=sizing.sizes["test"][1],
            note="sealed: job 1 never opens this folder; keys are SHA-256 of the split keys",
        )
        write_manifest(sealed_path, sealed)
        manifest = dict(
            common_by_shard["main"],
            shard="main",
            files=shards["main"].close("epi_key", str),
            rows=sizing.sizes["main"][0],
            episodes=sizing.sizes["main"][1],
            sets=list(split.SETS),
            counts=sizing.counts,
            heldout_driver=sizing.heldout_driver,
            push_counts_all_worlds=world_push_counts,
            sealed=dict(
                dir=os.path.relpath(self.sealed_directory, self.output_directory),
                manifest_sha256=episodes.file_sha256(sealed_path),
            ),
        )
        if sizing.heldout_drivers is not None:
            manifest["heldout_drivers"] = sizing.heldout_drivers
        write_manifest(self.output_directory / "manifest.json", manifest)
        return manifest
