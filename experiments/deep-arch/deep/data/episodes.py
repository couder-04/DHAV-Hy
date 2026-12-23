"""Load recorded episodes and identify unusable ticks."""

import glob
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.s2 import targets
from deep.s2.targets.heads import canonical_truth_names

LOADER_VERSION = "p1-2026-11-24"
BLOWUP_SPEED_M_S = 20.0
ARRAY_NAMES = ("seen", "clean", "sent", "truth", "t", "epi")
_FOLDER_EPISODE_STRIDE = 10**7


@dataclass(frozen=True)
class Data:
    """Collected arrays in episode and tick order.

    Attributes
    ----------
    seen, clean : ndarray
        Observations of shape (row_count, 60) in recorded units and dtype.
    sent : ndarray
        Issued actions of shape (row_count, 16) in recorded units and dtype.
    truth : ndarray
        Shape (row_count, head_count), in recorded units and dtype.
    t, epi : ndarray
        Time in seconds and integer episode ID, of shape (row_count,).
    worlds : ndarray
        World parameters of shape (episode_count, world_column_count).
    world_epi : ndarray
        Integer episode ID of each world row, of shape (episode_count,).
    """

    seen: NDArray
    clean: NDArray
    sent: NDArray
    truth: NDArray
    t: NDArray
    epi: NDArray
    worlds: NDArray
    world_names: list[str]
    world_epi: NDArray
    phys: dict[int, dict[str, Any]] = field(default_factory=dict)
    digest: str = ""


# Cache by file identity so repeated checks can share a full-file digest.
_file_hashes: dict[tuple[str, int, int], str] = {}


def file_sha256(path: str | Path, chunk_bytes: int = 1 << 22) -> str:
    """Hash the full file, memoising by resolved path, size and timestamp."""
    file_path = Path(path)
    stat = file_path.stat()
    cache_identity = (str(file_path.resolve()), stat.st_size, stat.st_mtime_ns)
    if cache_identity not in _file_hashes:
        digest = hashlib.sha256()
        with file_path.open("rb") as source:
            for block in iter(lambda: source.read(chunk_bytes), b""):
                digest.update(block)
        _file_hashes[cache_identity] = digest.hexdigest()
    return _file_hashes[cache_identity]


def data_files(directory: str | Path) -> list[Path]:
    """List collect metadata, world arrays and each part with its sidecar."""
    directory = Path(directory)
    candidates = [directory / "collect.json", directory / "worlds.npz"]
    for part_path in sorted(glob.glob(f"{directory}/part_*.npz")):
        candidates += [Path(part_path), Path(part_path).with_suffix(".json")]
    return [path for path in candidates if path.exists()]


def _json_value(value: object) -> object:
    """Convert NumPy values to canonical JSON values for the cache key."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def cache_key(
    directories: Sequence[str | Path], config_values: dict[str, Any] | None = None
) -> str:
    """Hash the inputs, loader version and canonical configuration together.

    Directory order sets episode IDs. Absolute paths can change when a
    collect is moved, so the digest only uses the file names.
    """
    digest = hashlib.sha256(f"loader {LOADER_VERSION}\n".encode())
    for directory_index, directory in enumerate(directories):
        for path in data_files(directory):
            digest.update(f"{directory_index}/{path.name} {file_sha256(path)}\n".encode())
    digest.update(
        json.dumps(
            config_values or {}, sort_keys=True, separators=(",", ":"), default=_json_value
        ).encode()
    )
    return digest.hexdigest()


def _truth_names(directory: Path) -> list[str]:
    with (directory / "collect.json").open(encoding="utf-8") as collect_file:
        recorded_names = json.load(collect_file)["truth_names"]
    unknown_names = [name for name in recorded_names if name not in targets.RECORDED_COLUMN_BY_NAME]
    if unknown_names:
        raise ValueError(
            f"{directory}: truth columns not in the Stage 2 target table: {unknown_names}"
        )
    return recorded_names


def _load_part(
    part_path: Path,
    truth_positions: list[int],
    episode_offset: int,
    parts: dict[str, list[NDArray]],
    driver_physics: dict[int, dict[str, Any]],
) -> None:
    with np.load(part_path) as part:
        for name, values in parts.items():
            array = part[name]
            if name == "truth" and len(array):
                # Earlier collects predate heads such as vx_com.
                array = np.stack(
                    [
                        (
                            array[:, position]
                            if position >= 0
                            else np.full(len(array), np.nan, array.dtype)
                        )
                        for position in truth_positions
                    ],
                    axis=1,
                )
            values.append(array + episode_offset if name == "epi" else array)
    with part_path.with_suffix(".json").open(encoding="utf-8") as part_file:
        part_physics = json.load(part_file)["phys"]
    for driver_index, constants in enumerate(part_physics):
        if driver_index in driver_physics and driver_physics[driver_index] != constants:
            earlier_constants = driver_physics[driver_index]
            raise ValueError(
                f"{part_path}: physics constants of driver {driver_index} differ "
                f"from an earlier part: {constants} vs {earlier_constants}"
            )
        driver_physics[driver_index] = constants


def load(directories: Sequence[str | Path]) -> Data:
    """Load collect directories and make episode IDs unique across them."""
    input_key = cache_key(directories)
    parts: dict[str, list[NDArray]] = {name: [] for name in ARRAY_NAMES}
    world_rows, world_episode_ids = [], []
    driver_physics: dict[int, dict[str, Any]] = {}
    world_names: list[str] = []
    names_by_folder = [_truth_names(Path(directory)) for directory in directories]
    names = canonical_truth_names([name for recorded in names_by_folder for name in recorded])
    for directory_index, directory in enumerate(directories):
        recorded = names_by_folder[directory_index]
        truth_positions = [recorded.index(name) if name in recorded else -1 for name in names]
        episode_offset = directory_index * _FOLDER_EPISODE_STRIDE
        with np.load(Path(directory) / "worlds.npz") as world_file:
            world_names = list(world_file["names"])
            worlds = world_file["worlds"]
        world_rows.append(worlds)
        world_episode_ids.append(np.arange(len(worlds)) + episode_offset)
        for part_path in sorted(glob.glob(f"{directory}/part_*.npz")):
            _load_part(Path(part_path), truth_positions, episode_offset, parts, driver_physics)
    arrays = {name: np.concatenate(values) for name, values in parts.items()}
    row_order = np.lexsort((arrays["t"], arrays["epi"]))
    if cache_key(directories) != input_key:
        raise RuntimeError(f"data changed on disk while loading {directories}: load again")
    return Data(
        **{name: array[row_order] for name, array in arrays.items()},
        worlds=np.concatenate(world_rows),
        world_names=world_names,
        world_epi=np.concatenate(world_episode_ids),
        phys=driver_physics,
        digest=input_key[:16],
    )


def bad_tick_mask(truth: NDArray) -> NDArray[np.bool_]:
    """Find falls or non-finite or excessive body velocities.

    Parameters
    ----------
    truth : ndarray
        Recorded truth of shape (tick_count, head_count), with body
        velocities in m/s.

    Returns
    -------
    ndarray of bool
        Shape (tick_count,), with True at invalid ticks.
    """
    body_velocity_m_s = truth[
        :, [targets.RECORDED_COLUMN_BY_NAME[name] for name in ("vx", "vy", "vz")]
    ]
    return (
        (truth[:, targets.RECORDED_COLUMN_BY_NAME["fall"]] > 0.5)
        | ~np.isfinite(body_velocity_m_s).all(1)
        | (np.abs(body_velocity_m_s) > BLOWUP_SPEED_M_S).any(1)
    )


def episode_slices(episode_ids: NDArray) -> list[tuple[int, int]]:
    """Return half-open row bounds from a (row_count,) integer ID array."""
    boundaries = np.r_[0, np.flatnonzero(np.diff(episode_ids)) + 1, len(episode_ids)]
    return [
        (int(start), int(stop)) for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]


def first_bad(truth: NDArray) -> tuple[int | None, bool]:
    """Return the first invalid tick and whether its recorded flag is a fall."""
    bad_ticks = np.flatnonzero(bad_tick_mask(truth))
    if not len(bad_ticks):
        return None, False
    first_bad_tick = int(bad_ticks[0])
    return first_bad_tick, bool(
        truth[first_bad_tick, targets.RECORDED_COLUMN_BY_NAME["fall"]] > 0.5
    )


def world_of(data: Data, episode_id: int) -> dict[str, Any]:
    """Return the world parameters indexed by name for the given episode."""
    matching_rows = np.flatnonzero(data.world_epi == episode_id)
    return (
        dict(zip(data.world_names, data.worlds[matching_rows[0]], strict=False))
        if len(matching_rows)
        else {}
    )


def driver_of(data: Data, episode_id: int) -> int:
    """Return the episode's driver index, defaulting to the first driver."""
    return int(world_of(data, episode_id).get("driver", 0))
