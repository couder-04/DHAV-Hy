"""Resolve stable keys and read the corresponding collect records."""

import glob
import hashlib
import json
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data import episodes
from deep.s0.parameters import WORLD_PARAMETER_NAMES
from deep.s2 import targets
from deep.s2.targets.heads import canonical_truth_names

WORLD_COLUMNS = [name for name in WORLD_PARAMETER_NAMES if name != "driver"]


def sha(text: str) -> str:
    """Hash canonical text using UTF-8 bytes."""
    return hashlib.sha256(text.encode()).hexdigest()


def key_hash(episode_key: str) -> str:
    """Encode a sealed episode key as its SHA-256 digest."""
    return sha(episode_key)


def folder_names(directories: Sequence[str | Path]) -> list[str]:
    """Find the shortest unique path suffix for each collect directory."""
    paths = [Path(directory).resolve() for directory in directories]
    if len(set(paths)) < len(paths):
        raise ValueError("the same folder is given twice")
    longest = max(len(path.parts) for path in paths)
    for suffix_size in range(1, longest):
        names = ["/".join(path.parts[1:][-suffix_size:]) for path in paths]
        if len(set(names)) == len(names):
            return names
    return ["/".join(path.parts[1:]) for path in paths]


def fingerprint(directory: str | Path) -> str:
    """Hash collect metadata and world-table contents independently of location."""
    digest = hashlib.sha256()
    for name in ("collect.json", "worlds.npz"):
        digest.update(f"{name} {episodes.file_sha256(Path(directory) / name)}\n".encode())
    return digest.hexdigest()


def folder_meta(directory: str | Path) -> dict[str, Any]:
    """Read collect metadata, its world table and driver names."""
    directory = Path(directory)
    with (directory / "collect.json").open(encoding="utf-8") as collect_file:
        metadata = json.load(collect_file)
    with np.load(directory / "worlds.npz") as world_archive:
        worlds = np.asarray(world_archive["worlds"], np.float64)
        world_names = [str(name) for name in world_archive["names"]]
    return dict(
        meta=metadata,
        args=metadata["args"] if isinstance(metadata.get("args"), dict) else {},
        worlds=worlds,
        world_names=world_names,
        truth_names=list(metadata["truth_names"]),
        drivers=[Path(driver).name for driver in metadata.get("drivers", [])],
    )


def parts(directory: str | Path) -> list[tuple[str, Path, dict[str, Any]]]:
    """List part stems, paths and sidecar metadata in part order."""
    records = []
    for part_name in sorted(glob.glob(f"{directory}/part_*.npz")):
        part_path = Path(part_name)
        sidecar = part_path.with_suffix(".json")
        metadata = {"episodes": [], "phys": []}
        if sidecar.exists():
            with sidecar.open(encoding="utf-8") as sidecar_file:
                metadata = json.load(sidecar_file)
        records.append((part_path.stem, part_path, metadata))
    return records


def truth_cols(
    truth_names: Sequence[str], where: str | Path = "", *, is_extended: bool = False
) -> list[int]:
    """Map recorded names to part columns, using -1 for missing heads."""
    unknown_names = [name for name in truth_names if name not in targets.RECORDED_COLUMN_BY_NAME]
    if unknown_names:
        raise ValueError(f"{where}: truth columns not in the Stage 2 target table: {unknown_names}")
    from deep.s2.targets.heads import EXTENDED_HEAD_NAMES  # noqa: PLC0415

    names = EXTENDED_HEAD_NAMES if is_extended else targets.RECORDED_HEAD_NAMES
    return [truth_names.index(name) if name in truth_names else -1 for name in names]


def map_truth(values: NDArray, columns: Sequence[int]) -> NDArray[np.float32]:
    """Align the float32 truth matrix to the recorded head order."""
    return np.stack(
        [
            values[:, column] if column >= 0 else np.full(len(values), np.nan, np.float32)
            for column in columns
        ],
        axis=1,
    ).astype(np.float32)


def driver_name(metadata: dict[str, Any], driver_index: int) -> str:
    """Resolve a local driver index against the collect metadata."""
    names = metadata["drivers"]
    return names[driver_index] if driver_index < len(names) else f"driver{driver_index}"


def world_id(metadata: dict[str, Any], world_index: int) -> str:
    """Hash the world row without its driver, filling missing values with NaN."""
    columns = {name: index for index, name in enumerate(metadata["world_names"])}
    worlds = metadata["worlds"]
    row = np.array(
        [
            worlds[world_index, columns[name]] if name in columns else np.nan
            for name in WORLD_COLUMNS
        ],
        np.float64,
    )
    return hashlib.sha256(row.tobytes()).hexdigest()[:24]


def _part_records(
    part_path: Path,
    folder_name: str,
    metadata: dict[str, Any],
    sidecar: dict[str, Any],
    row_arrays: dict[str, NDArray],
) -> Iterator[dict[str, Any]]:
    episode_ids = row_arrays["epi"]
    metadata_by_episode = {int(record["episode"]): record for record in sidecar.get("episodes", [])}
    for start_row, stop_row in episodes.episode_slices(episode_ids):
        episode_index = int(episode_ids[start_row])
        worlds = metadata["worlds"]
        if not 0 <= episode_index < len(worlds):
            raise ValueError(
                f"{part_path}: episode {episode_index} has no row in worlds.npz "
                f"({len(worlds)} rows)"
            )
        world_row = worlds[episode_index]
        world = dict(zip(metadata["world_names"], world_row, strict=False))
        driver_index = int(world.get("driver", 0))
        episode_info = metadata_by_episode.get(episode_index, {})
        yield dict(
            key=f"{folder_name}/{part_path.stem}/{episode_index}",
            folder=folder_name,
            part=part_path.stem,
            idx=episode_index,
            world=world,
            world_row=world_row,
            world_names=metadata["world_names"],
            driver=driver_name(metadata, driver_index),
            driver_idx=driver_index,
            seed=episode_info.get("seed"),
            info=episode_info,
            phys=sidecar.get("phys", []),
            **{name: values[start_row:stop_row] for name, values in row_arrays.items()},
        )


def iter_episodes(
    directory: str | Path,
    folder_name: str,
    arrays: Sequence[str] = ("seen", "clean", "sent", "truth"),
    fm: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield episode arrays and metadata in part, episode and clock order."""
    metadata = fm or folder_meta(directory)
    is_extended = canonical_truth_names(metadata["truth_names"]) != targets.RECORDED_HEAD_NAMES
    columns = (
        truth_cols(metadata["truth_names"], directory, is_extended=is_extended)
        if "truth" in arrays
        else None
    )
    for _, part_path, sidecar in parts(directory):
        with np.load(part_path) as archive:
            episode_ids, time_s = archive["epi"], archive["t"]
            if not len(episode_ids):
                continue
            order = np.lexsort((time_s, episode_ids))
            row_arrays = {name: archive[name][order] for name in arrays}
        if columns is not None:
            row_arrays["truth"] = map_truth(row_arrays["truth"], columns)
        if "epi" in row_arrays or "t" in row_arrays:
            # These arrays are already included in every episode record.
            duplicate = "t" if "t" in row_arrays else "epi"
            raise TypeError(f"dict() got multiple values for keyword argument '{duplicate}'")
        row_arrays = {"t": time_s[order], "epi": episode_ids[order], **row_arrays}
        yield from _part_records(part_path, folder_name, metadata, sidecar, row_arrays)


def scan(directories: Sequence[str | Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect episode and folder records used by the split rules."""
    names = folder_names(directories)
    records, folders, directory_by_digest = [], {}, {}
    for directory, folder_name in sorted(
        zip(directories, names, strict=False), key=lambda pair: pair[1]
    ):
        metadata = folder_meta(directory)
        digest = fingerprint(directory)
        if digest in directory_by_digest:
            duplicate = directory_by_digest[digest]
            raise ValueError(
                f"{directory} and {duplicate} have the same collect.json and worlds.npz "
                "(a copied folder)"
            )
        directory_by_digest[digest] = directory
        episode_count = 0
        for episode in iter_episodes(directory, folder_name, arrays=("truth",), fm=metadata):
            first_bad_tick, is_fall = episodes.first_bad(episode["truth"])
            records.append(
                dict(
                    key=episode["key"],
                    folder=folder_name,
                    driver=episode["driver"],
                    seed=episode["seed"],
                    world=world_id(metadata, episode["idx"]),
                    steps=len(episode["t"]),
                    fell=first_bad_tick is not None and is_fall,
                    blowup=first_bad_tick is not None and not is_fall,
                    motor_changed=any(
                        change_s <= episode["t"][-1]
                        for change_s in episode["info"].get("motor_change_times_s", ())
                    ),
                )
            )
            episode_count += 1
        folders[folder_name] = dict(
            fingerprint=digest,
            episodes=episode_count,
            requested=len(metadata["worlds"]),
            drivers=metadata["drivers"],
            collect_seed=metadata["args"].get("seed"),
        )
    counts = Counter(record["key"] for record in records)
    duplicates = sorted(key for key, count in counts.items() if count > 1)[:5]
    if duplicates:
        raise ValueError(f"episodes saved twice (same key): {duplicates}")
    return records, folders
