"""Compute resistance corrections and measure their effects on collected episodes."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.data import split
from deep.s0.physics import GRAVITY_M_S2
from deep.s2.targets import RECORDED_COLUMN_BY_NAME

ROBOT_MASS_KG = 22.91
MASS_TOLERANCE_KG = 0.1
AIR_DENSITY_KG_M3 = 1.225
DROP_REASON = "mass_bug_push"
RESISTANCE_FORMULA = (
    f"rolling + 0.5 * {AIR_DENSITY_KG_M3} * air_drag * (vx^2 + vy^2 + vz^2) "
    f"/ (({ROBOT_MASS_KG} * link_mass + payload_kg) * {GRAVITY_M_S2})"
)
VELOCITY_COLUMNS = [RECORDED_COLUMN_BY_NAME[name] for name in ("vx", "vy", "vz")]

FALL_WINDOW_TICKS = 50
MASS_PERCENTILES = (0, 10, 50, 90, 100)
RESISTANCE_ABSOLUTE_TOLERANCE = 1e-6
RESISTANCE_RELATIVE_TOLERANCE = 1e-6


@dataclass(frozen=True)
class _ResistanceError:
    """Maximum dimensionless errors over an episode's finite label pairs."""

    max_abs: float | None
    max_relative: float | None
    is_outside_tolerance: bool


@dataclass(frozen=True)
class _EpisodeMass:
    """Record the sidecar mass, push and fall outcomes, and label comparison."""

    key: str
    folder: str
    data_set: str
    mass_kg: float | None
    payload_kg: float
    is_wrong_mass: bool
    is_pushed: bool
    fell: bool
    fell_within_1s_of_first_push: bool
    has_scheduled_push_without_label: bool
    resistance_error: _ResistanceError


@dataclass(frozen=True)
class _FolderScan:
    """Pair a split folder's fingerprint with its measured episodes."""

    name: str
    fingerprint: str
    episodes: list[_EpisodeMass]


def right_mass_kg(payload_kg: float, link_mass: float = 1.0) -> float:
    """Return the robot subtree mass in kilograms: 22.91 kg x link_mass + payload.

    The collector scales every robot body (not the payload) by the world's `link_mass`
    (0.9-1.1, `deep/data/collection/scene.py`), so the brief's 22.91 + payload holds at 1.0 only.
    """
    return ROBOT_MASS_KG * link_mass + payload_kg


def recompute_resistance(
    truth: NDArray, payload_kg: float, link_mass: float = 1.0
) -> NDArray[np.float64]:
    """Recompute the dimensionless resistance with the robot subtree mass.

    Parameters
    ----------
    truth : ndarray
        Truth of shape (tick_count, recorded_head_count) in recorded order.
        Velocity is in m/s, air drag in m² and rolling is dimensionless.
    payload_kg : float
        The world's recorded payload in kilograms.
    link_mass : float
        The world's robot body mass factor (unitless).

    Returns
    -------
    ndarray of float64
        Dimensionless resistance of shape (tick_count,).
    """
    velocity_m_s = truth[:, VELOCITY_COLUMNS].astype(np.float64)
    speed_squared_m2_s2 = np.sum(np.square(velocity_m_s), axis=1)
    air_drag_m2 = truth[:, RECORDED_COLUMN_BY_NAME["air_drag"]].astype(np.float64)
    rolling = truth[:, RECORDED_COLUMN_BY_NAME["rolling"]].astype(np.float64)
    drag_n = 0.5 * AIR_DENSITY_KG_M3 * air_drag_m2 * speed_squared_m2_s2
    return rolling + drag_n / (right_mass_kg(payload_kg, link_mass) * GRAVITY_M_S2)


def _resistance_error(
    truth: NDArray[np.float32], payload_kg: float, link_mass: float, *, is_wrong_mass: bool
) -> _ResistanceError:
    corrected = recompute_resistance(truth, payload_kg, link_mass)
    stored = truth[:, RECORDED_COLUMN_BY_NAME["resistance"]]
    finite = np.isfinite(corrected) & np.isfinite(stored)
    if not finite.any():
        return _ResistanceError(None, None, False)
    absolute_error = np.abs(corrected[finite] - stored[finite])
    max_abs = float(absolute_error.max())
    if is_wrong_mass:
        return _ResistanceError(max_abs, None, False)
    stored_magnitude = np.abs(stored[finite].astype(np.float64))
    # Use the smallest positive float32 value for a stored zero.
    denominator = np.maximum(stored_magnitude, np.finfo(np.float32).smallest_subnormal)
    tolerance = RESISTANCE_ABSOLUTE_TOLERANCE + RESISTANCE_RELATIVE_TOLERANCE * stored_magnitude
    return _ResistanceError(
        max_abs,
        float((absolute_error / denominator).max()),
        bool((absolute_error > tolerance).any()),
    )


def _episode_mass(episode: dict[str, Any], data_set: str) -> _EpisodeMass:
    world = episode["world"]
    payload_kg = float(world["payload_kg"])
    link_mass = float(world.get("link_mass", 1.0))
    recorded_mass_kg = episode["info"].get("mass_kg")
    mass_kg = None if recorded_mass_kg is None else float(recorded_mass_kg)
    is_wrong_mass = (
        mass_kg is not None
        and abs(mass_kg - right_mass_kg(payload_kg, link_mass)) > MASS_TOLERANCE_KG
    )
    truth = episode["truth"]
    push_ticks = np.flatnonzero(truth[:, RECORDED_COLUMN_BY_NAME["push_recent"]] > 0.5)
    fall_ticks = np.flatnonzero(truth[:, RECORDED_COLUMN_BY_NAME["fall"]] > 0.5)
    has_push_label = bool(push_ticks.size)
    has_scheduled_push = world.get("push_count", 0) >= 1 and world.get("push_dv", 0) > 0
    is_pushed = bool(world.get("start", 0) == 3 or (has_scheduled_push and has_push_label))
    fell = bool(fall_ticks.size)
    fell_within_1s_of_first_push = bool(
        is_pushed
        and has_push_label
        and fell
        and 0 <= fall_ticks[0] - push_ticks[0] <= FALL_WINDOW_TICKS
    )
    return _EpisodeMass(
        key=episode["key"],
        folder=episode["folder"],
        data_set=data_set,
        mass_kg=mass_kg,
        payload_kg=payload_kg,
        is_wrong_mass=is_wrong_mass,
        is_pushed=is_pushed,
        fell=fell,
        fell_within_1s_of_first_push=fell_within_1s_of_first_push,
        has_scheduled_push_without_label=bool(has_scheduled_push and not has_push_label),
        resistance_error=_resistance_error(
            truth, payload_kg, link_mass, is_wrong_mass=is_wrong_mass
        ),
    )


def _scan_folder(directory: Path, name: str) -> _FolderScan:
    data_set = directory.parent.name
    records = [
        _episode_mass(episode, data_set)
        for episode in split.iter_episodes(directory, name, arrays=("truth",))
    ]
    return _FolderScan(name, split.fingerprint(directory), records)


def scan_folders(
    directories: Sequence[str | Path], workers: int
) -> tuple[dict[str, str], list[_EpisodeMass]]:
    """Read recorded truth and episode metadata by folder in parallel."""
    if not directories or workers < 1:
        raise ValueError("mass fix needs at least one collect folder and one worker")
    paths = [Path(directory).resolve() for directory in directories]
    names = split.folder_names(paths)
    if workers == 1:
        scans = [_scan_folder(path, name) for path, name in zip(paths, names, strict=True)]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(paths))) as executor:
            scans = list(executor.map(_scan_folder, paths, names))
    folders = {scan.name: scan.fingerprint for scan in scans}
    episodes = sorted(
        (episode for scan in scans for episode in scan.episodes), key=lambda episode: episode.key
    )
    duplicates = sorted(
        key for key, count in Counter(row.key for row in episodes).items() if count > 1
    )
    if duplicates:
        raise ValueError(f"episodes saved twice (same key): {duplicates[:5]}")
    return folders, episodes


def _share(event_count: int, episode_count: int) -> float | None:
    return event_count / episode_count if episode_count else None


def _fall_stats(records: Sequence[_EpisodeMass]) -> dict[str, float | int | None]:
    pushed = [record for record in records if record.is_pushed]
    unpushed = [record for record in records if not record.is_pushed]
    return dict(
        pushed=len(pushed),
        fall_rate_pushed=_share(sum(record.fell for record in pushed), len(pushed)),
        fall_rate_not_pushed=_share(sum(record.fell for record in unpushed), len(unpushed)),
        fall_within_1s_of_first_push=_share(
            sum(record.fell_within_1s_of_first_push for record in pushed), len(pushed)
        ),
    )


def _resistance_stats(
    wrong: Sequence[_EpisodeMass], right: Sequence[_EpisodeMass]
) -> dict[str, Any]:
    shifts = [
        row.resistance_error.max_abs for row in wrong if row.resistance_error.max_abs is not None
    ]
    right_errors = [row.resistance_error for row in right]
    return dict(
        relabel_shift=dict(
            max=max(shifts, default=None), mean=float(np.mean(shifts)) if shifts else None
        ),
        right_mass_equality=dict(
            max_abs=max(
                (error.max_abs for error in right_errors if error.max_abs is not None), default=None
            ),
            max_relative=max(
                (error.max_relative for error in right_errors if error.max_relative is not None),
                default=None,
            ),
            episodes_above_tolerance=sum(error.is_outside_tolerance for error in right_errors),
        ),
    )


def _stats(records: Sequence[_EpisodeMass]) -> dict[str, Any]:
    wrong = [record for record in records if record.is_wrong_mass]
    right = [record for record in records if not record.is_wrong_mass]
    wrong_mass_kg = [record.mass_kg for record in wrong if record.mass_kg is not None]
    quantiles_kg = (
        np.percentile(wrong_mass_kg, MASS_PERCENTILES).tolist()
        if wrong_mass_kg
        else [None] * len(MASS_PERCENTILES)
    )
    wrong_falls, right_falls = _fall_stats(wrong), _fall_stats(right)
    return dict(
        episodes=len(records),
        wrong_mass=dict(count=len(wrong), share=_share(len(wrong), len(records))),
        missing_mass=sum(record.mass_kg is None for record in records),
        pushed=dict(wrong=wrong_falls.pop("pushed"), right=right_falls.pop("pushed")),
        push_count_without_label=sum(record.has_scheduled_push_without_label for record in records),
        falls=dict(wrong=wrong_falls, right=right_falls),
        wrong_mass_quantiles_kg=dict(zip(map(str, MASS_PERCENTILES), quantiles_kg, strict=True)),
        **_resistance_stats(wrong, right),
    )


def summarize(records: Sequence[_EpisodeMass]) -> dict[str, Any]:
    """Summarize all episodes and each data set (the collect folder's parent)."""
    by_data_set: dict[str, list[_EpisodeMass]] = defaultdict(list)
    for record in records:
        by_data_set[record.data_set].append(record)
    return dict(
        overall=_stats(records),
        by_data_set={name: _stats(rows) for name, rows in sorted(by_data_set.items())},
    )
