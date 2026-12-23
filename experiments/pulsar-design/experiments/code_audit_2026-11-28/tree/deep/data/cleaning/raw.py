"""Check raw collect folders and reproduce their grouped split."""

import glob
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data import episodes, split
from deep.data.cleaning.report import accounting, prefix_copies
from deep.data.cleaning.rules import PREFIX, check_status, episode_cut
from deep.s2 import targets

SETTING_KEYS = ("duration", "cmd_mode", "budget", "delays_always", "actuator")


def _prefix_hash(*arrays: NDArray) -> str:
    digest = hashlib.sha256()
    for values in arrays:
        digest.update(np.ascontiguousarray(values, np.float32).tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class _Folder:
    directory: str | Path
    name: str
    columns: list[int]
    truth_column_count: int
    world_count: int


class _RawMeasurements:
    def __init__(self, prefix: int) -> None:
        self.prefix = prefix
        self.problems: list[str] = []
        self.reference: tuple[tuple[Any, ...], str | Path] | None = None
        self.seeds: dict[int, str] = {}
        self.episode_count = 0
        self.missing_columns: dict[str, list[str]] = {}
        self.records: list[dict[str, Any]] = []
        self.fingerprints: dict[str, list[str]] = {}
        self.nonfinite_counts = dict(
            frames_nonfinite_rows=0, truth_inf_rows=0, episodes_with_nonfinite_frames=0
        )
        self.nan_counts = np.zeros(len(targets.RECORDED_HEAD_NAMES))
        self.rows_before_cut = 0
        self.short_episodes = 0

    def add_folder(self, directory: str | Path, name: str) -> None:
        metadata = split.folder_meta(directory)
        signature = (tuple(metadata["drivers"]),) + tuple(
            metadata["args"].get(name_key) for name_key in SETTING_KEYS
        )
        self.reference = self.reference or (signature, directory)
        if signature != self.reference[0]:
            self.problems.append(
                f"{directory}: settings differ from {self.reference[1]}: "
                f"{signature} vs {self.reference[0]}"
            )
        unknown_columns = [
            column_name
            for column_name in metadata["truth_names"]
            if column_name not in targets.RECORDED_COLUMN_BY_NAME
        ]
        if unknown_columns:
            self.problems.append(
                f"{directory}: truth columns not in the Stage 2 target table: {unknown_columns}"
            )
            return
        missing = [
            column_name
            for column_name in targets.RECORDED_HEAD_NAMES
            if column_name not in metadata["truth_names"]
        ]
        if missing:
            self.missing_columns[name] = missing
        columns = split.truth_cols(metadata["truth_names"], directory)

        saved: dict[int, bool] = {}
        dropped: dict[int, Any] = {}
        folder = _Folder(
            directory, name, columns, len(metadata["truth_names"]), len(metadata["worlds"])
        )
        for path in sorted(glob.glob(f"{directory}/part_*.npz")):
            self._add_part(folder, Path(path), saved, dropped)
        self._record_outcomes(name, metadata, saved, dropped)

    def _add_part(
        self, folder: _Folder, part_path: Path, saved: dict[int, bool], dropped: dict[int, Any]
    ) -> None:
        directory, name = folder.directory, folder.name
        metadata_path = part_path.with_suffix(".json")
        if not metadata_path.exists():
            self.problems.append(f"{part_path}: no json")
            return
        with metadata_path.open() as metadata_file:
            info = json.load(metadata_file)
        valid_episode_ids = {
            episode_record["episode"]
            for episode_record in info["episodes"]
            if "error" not in episode_record
        }
        for episode_record in info["episodes"]:
            if "error" in episode_record:
                dropped[int(episode_record["episode"])] = episode_record["error"]
            elif "seed" in episode_record:
                seed = episode_record["seed"]
                if seed in self.seeds:
                    self.problems.append(
                        f"{directory}: world seed {seed} also in {self.seeds[seed]} "
                        "(duplicate world)"
                    )
                self.seeds[seed] = f"{name}#{episode_record['episode']}"
        with np.load(part_path) as archive:
            arrays = {
                name_key: archive[name_key]
                for name_key in ("seen", "clean", "sent", "truth", "t", "epi")
            }
        row_count = len(arrays["t"])
        expected_shapes = {
            "seen": (row_count, 60),
            "clean": (row_count, 60),
            "sent": (row_count, 16),
            "truth": (row_count, folder.truth_column_count),
            "epi": (row_count,),
        }
        bad_shape = [
            f"{name_key} {arrays[name_key].shape} want {shape}"
            for name_key, shape in expected_shapes.items()
            if arrays[name_key].shape != shape
        ]
        if bad_shape:
            self.problems.append(f"{part_path}: shapes {bad_shape}")
            return
        episode_ids = set(np.unique(arrays["epi"]).tolist())
        if episode_ids - valid_episode_ids:
            self.problems.append(
                f"{part_path}: frames for episodes not in its json: "
                f"{sorted(episode_ids - valid_episode_ids)[:5]}"
            )
        duplicate_ids = episode_ids & set(saved)
        if duplicate_ids:
            self.problems.append(f"{part_path}: episodes saved twice: {sorted(duplicate_ids)[:5]}")
        for episode_index in episode_ids:
            if (np.diff(arrays["t"][arrays["epi"] == episode_index]) <= 0).any():
                self.problems.append(f"{part_path}: episode {episode_index} frames out of order")
        self._measure_part(folder, part_path, arrays, saved)

    def _measure_part(
        self, folder: _Folder, part_path: Path, arrays: dict[str, NDArray], saved: dict[int, bool]
    ) -> None:
        order = np.lexsort((arrays["t"], arrays["epi"]))
        arrays = {name_key: values[order] for name_key, values in arrays.items()}
        truth = split.map_truth(arrays["truth"], folder.columns)
        for start_row, stop_row in episodes.episode_slices(arrays["epi"]):
            episode_index = int(arrays["epi"][start_row])
            if not 0 <= episode_index < folder.world_count:
                self.problems.append(
                    f"{part_path}: episode {episode_index} has no row in worlds.npz"
                )
                continue
            key = f"{folder.name}/{part_path.stem}/{episode_index}"
            episode_truth = truth[start_row:stop_row]
            stop_tick, is_blowup, _ = episode_cut(episode_truth)
            saved[episode_index] = is_blowup
            frames = [
                arrays[name_key][start_row:stop_row][:stop_tick]
                for name_key in ("seen", "clean", "sent")
            ]
            bad_rows = (
                ~np.all([np.isfinite(values).all(1) for values in frames], 0)
                if stop_tick
                else np.zeros(0, bool)
            )
            self.nonfinite_counts["frames_nonfinite_rows"] += int(bad_rows.sum())
            self.nonfinite_counts["episodes_with_nonfinite_frames"] += int(bad_rows.any())
            self.nonfinite_counts["truth_inf_rows"] += int(
                np.isinf(episode_truth[:stop_tick]).any(1).sum()
            )
            self.nan_counts += np.isnan(episode_truth[:stop_tick]).sum(0)
            self.rows_before_cut += stop_tick
            prefix_ticks = min(self.prefix, stop_row - start_row)
            self.short_episodes += prefix_ticks < self.prefix
            fingerprint = _prefix_hash(
                arrays["seen"][start_row : start_row + prefix_ticks],
                arrays["clean"][start_row : start_row + prefix_ticks],
                arrays["sent"][start_row : start_row + prefix_ticks],
            )
            self.fingerprints.setdefault(fingerprint, []).append(key)

    def _record_outcomes(
        self, name: str, metadata: dict[str, Any], saved: dict[int, bool], dropped: dict[int, Any]
    ) -> None:
        world_columns = {
            column_name: column_index
            for column_index, column_name in enumerate(metadata["world_names"])
        }
        for episode_index in range(len(metadata["worlds"])):
            world_row = metadata["worlds"][episode_index]
            outcome = (
                ("blowup" if saved[episode_index] else "usable")
                if episode_index in saved
                else ("dropped" if episode_index in dropped else "missing")
            )
            self.records.append(
                dict(
                    folder=name,
                    idx=episode_index,
                    driver=split.driver_name(metadata, int(world_row[world_columns["driver"]])),
                    cmd_delay=(
                        float(world_row[world_columns["cmd_delay_ms"]])
                        if "cmd_delay_ms" in world_columns
                        else np.nan
                    ),
                    outcome=outcome,
                    error=dropped.get(episode_index),
                )
            )
        self.episode_count += len(saved)

    def report(
        self,
        folder_count: int,
        partition: dict[str, Any] | None,
        split_problems: list[str],
        rebuild: dict[str, Any] | None,
    ) -> dict[str, Any]:
        report = {"split_rebuild": rebuild} if rebuild is not None else {}
        report["L2.1"] = dict(
            status=check_status(not self.problems and not split_problems),
            problems=self.problems[:40] + split_problems[:40],
            n_problems=len(self.problems) + len(split_problems),
            episodes=self.episode_count,
            folders=folder_count,
            distinct_world_seeds=len(self.seeds),
            missing_truth_columns=self.missing_columns,
            verdict="VALID" if not self.problems and not split_problems else "INVALID",
        )
        report["N2"] = accounting(self.records)
        report["N3"] = prefix_copies(self.fingerprints, partition, self.short_episodes)
        nan_share = {
            label_name: float(self.nan_counts[column_index] / max(self.rows_before_cut, 1))
            for column_index, label_name in enumerate(targets.RECORDED_HEAD_NAMES)
            if self.nan_counts[column_index]
        }
        report["L2.4"] = dict(
            status=check_status(
                self.nonfinite_counts["frames_nonfinite_rows"] == 0
                and self.nonfinite_counts["truth_inf_rows"] == 0
            ),
            rows_before_cut=int(self.rows_before_cut),
            label_nan_share=nan_share,
            **self.nonfinite_counts,
        )
        return report


def raw_checks(
    directories: Sequence[str | Path],
    *,
    split_json: str | Path | None = None,
    count: int | None = None,
    prefix: int = PREFIX,
) -> dict[str, Any]:
    """Check collect folders, including split membership and prefix overlap."""
    partition = split.load_split(split_json) if split_json else None
    names = split.folder_names(directories)
    measurements = _RawMeasurements(prefix)
    for directory, name in sorted(zip(directories, names, strict=False), key=lambda pair: pair[1]):
        measurements.add_folder(directory, name)
    if count is not None and measurements.episode_count < count:
        measurements.problems.append(
            f"only {measurements.episode_count} episodes, expected {count}"
        )
    split_problems: list[str] = []
    rebuild = None
    if partition is not None:
        rebuild = _check_partition(partition, directories, names, split_problems)
    return measurements.report(len(directories), partition, split_problems, rebuild)


def _check_partition(
    partition: dict[str, Any],
    directories: Sequence[str | Path],
    names: list[str],
    split_problems: list[str],
) -> dict[str, Any]:
    for directory, name in zip(directories, names, strict=False):
        if name not in partition["folders"]:
            split_problems.append(f"{name}: not in the split")
        elif split.fingerprint(directory) != partition["folders"][name]["fingerprint"]:
            split_problems.append(f"{name}: fingerprint differs from the split's")
    split_records, folders = split.scan(directories)
    split_problems += split.check_split(partition, split_records)
    for name, folder in folders.items():
        if (
            name in partition["folders"]
            and partition["folders"][name]["episodes"] != folder["episodes"]
        ):
            split_problems.append(
                f"{name}: {folder['episodes']} episodes, split has "
                f"{partition['folders'][name]['episodes']}"
            )
    return _rebuild(partition, split_records, folders, directories)


def _rebuild(
    partition: dict[str, Any],
    split_records: list[dict[str, Any]],
    folders: dict[str, Any],
    directories: Sequence[str | Path],
) -> dict[str, Any]:
    """Check whether rebuilt keys and sets are independent of folder order."""
    heldout = (
        partition["heldout_driver"]
        if partition["heldout_driver"] != partition["heldout_rule_pick"]
        else None
    )
    reversed_names = split.folder_names(list(directories)[::-1])[::-1]
    same_names = reversed_names == split.folder_names(directories)
    reversed_records = sorted(split_records, key=lambda record: record["folder"], reverse=True)
    rebuilt = split.build(
        reversed_records,
        folders,
        partition["gait_family"],
        options=split.SplitOptions(
            seed=partition["seed"], frac=tuple(partition["frac"]), heldout=heldout
        ),
    )
    is_stable = rebuilt["split_hash"] == partition["split_hash"] and same_names
    return dict(
        status=check_status(is_stable),
        same_names=same_names,
        split_hash=partition["split_hash"],
        rebuilt_hash=rebuilt["split_hash"],
    )
