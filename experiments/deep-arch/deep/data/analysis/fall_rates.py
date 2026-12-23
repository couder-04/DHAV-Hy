"""Summarize observed falls and horizon labels across collect folders."""

import argparse
import csv
import json
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from deep.data.analysis.fall_exposure import UNKNOWN_SEGMENT, episode_exposure, segment_schedule
from deep.data.directory_args import add_directory_arguments, collect_directories
from deep.data.labels import labels
from deep.data.split import folder_meta, iter_episodes

FALL_HEADS = ("fall_h05", "fall_h10")
OUTPUT_NAMES = ("fall_rates.json", "fall_rates_driver.csv", "fall_rates_segment.csv")
COUNT_NAMES = (
    "episodes",
    "exposure_s",
    "falls",
    "off_terrain_observed_episodes",
    "off_terrain_episodes",
    "falls_after_off_terrain",
    *(f"{head}_{count}" for head in FALL_HEADS for count in ("labelled_ticks", "positive_ticks")),
)
RATE_NAMES = (
    "falls_per_minute",
    "episodes_fallen_share",
    *(f"{head}_positive_tick_share" for head in FALL_HEADS),
)

type GroupCounts = dict[str, Counter[str]]
type RateRow = dict[str, str | int | float | None]


@dataclass(frozen=True)
class FolderRates:
    """Additive counts and schedule availability for one collect directory."""

    dataset: str
    drivers: GroupCounts
    segments: GroupCounts
    unknown_reason: str | None


def _add_observation(
    counts: Counter[str], exposure_s: float, fall_labels: np.ndarray, *, has_observed_exit: bool
) -> None:
    counts["episodes"] += 1
    counts["exposure_s"] += exposure_s
    counts["off_terrain_observed_episodes"] += int(has_observed_exit)
    for column, head in enumerate(FALL_HEADS):
        head_labels = fall_labels[:, column]
        counts[f"{head}_labelled_ticks"] += int(np.count_nonzero(~np.isnan(head_labels)))
        counts[f"{head}_positive_ticks"] += int(np.count_nonzero(head_labels == 1))


def _scan_folder(directory: Path) -> FolderRates:
    metadata = folder_meta(directory)
    schedule = segment_schedule(metadata)
    drivers: GroupCounts = {}
    segments: GroupCounts = {}
    for episode in iter_episodes(directory, directory.name, arrays=("truth",), fm=metadata):
        exposure = episode_exposure(episode, schedule)
        fall_labels = labels(episode["truth"], FALL_HEADS, time_s=episode["t"])
        driver = drivers.setdefault(episode["driver"], Counter())
        has_observed_exit = exposure.is_off_terrain_observed
        _add_observation(
            driver, exposure.exposure_s, fall_labels, has_observed_exit=has_observed_exit
        )
        for segment in {*exposure.segment_seconds, *np.unique(exposure.tick_segments)}:
            counts = segments.setdefault(segment, Counter())
            _add_observation(
                counts,
                exposure.segment_seconds.get(segment, 0.0),
                fall_labels[exposure.tick_segments == segment],
                has_observed_exit=has_observed_exit,
            )
        if exposure.fall_segment is not None:
            fall = segments.setdefault(exposure.fall_segment, Counter())
            driver["falls"] += 1
            fall["falls"] += 1
            driver["falls_after_off_terrain"] += int(exposure.is_fall_after_off_terrain)
            fall["falls_after_off_terrain"] += int(exposure.is_fall_after_off_terrain)
        if exposure.off_terrain_segment is not None:
            driver["off_terrain_episodes"] += 1
            segments.setdefault(exposure.off_terrain_segment, Counter())[
                "off_terrain_episodes"
            ] += 1
    unknown_reason = schedule.unknown_reason if UNKNOWN_SEGMENT in segments else None
    return FolderRates(directory.parent.name, drivers, segments, unknown_reason)


def _rate(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def _rows(folders: list[FolderRates], group_name: str) -> list[RateRow]:
    groups: dict[tuple[str, str], Counter[str]] = {}
    for folder in folders:
        folder_groups = folder.drivers if group_name == "driver" else folder.segments
        for name, counts in folder_groups.items():
            groups.setdefault((folder.dataset, name), Counter()).update(counts)
    rows = []
    for (dataset, name), counts in sorted(groups.items()):
        row = dict(dataset=dataset, **{group_name: name})
        row.update({field: counts[field] for field in COUNT_NAMES})
        if not counts["off_terrain_observed_episodes"]:
            row["off_terrain_episodes"] = row["falls_after_off_terrain"] = None
        row["falls_per_minute"] = _rate(60 * counts["falls"], counts["exposure_s"])
        row["episodes_fallen_share"] = _rate(counts["falls"], counts["episodes"])
        for head in FALL_HEADS:
            row[f"{head}_positive_tick_share"] = _rate(
                counts[f"{head}_positive_ticks"], counts[f"{head}_labelled_ticks"]
            )
        rows.append(row)
    return rows


def _write_tables(output_dir: Path, report: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for filename in OUTPUT_NAMES:
            path = output_dir / filename
            with path.open("x", encoding="utf-8", newline="") as output_file:
                created.append(path)
                if filename.endswith(".json"):
                    json.dump(report, output_file, indent=2, allow_nan=False)
                    output_file.write("\n")
                else:
                    group = "driver" if filename == OUTPUT_NAMES[1] else "segment"
                    writer = csv.DictWriter(
                        output_file, ("dataset", group, *COUNT_NAMES, *RATE_NAMES)
                    )
                    writer.writeheader()
                    writer.writerows(report[f"by_{group}"])
    except BaseException:
        for path in created:
            path.unlink()
        raise


def write_fall_rates(
    directories: Sequence[str | Path], output_dir: Path, *, workers: int | None = None
) -> dict[str, Any]:
    """Scan collect directories and create the three tables once."""
    paths = [Path(directory).resolve() for directory in directories]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("provide at least one collect folder without duplicates")
    if workers is not None and workers < 1:
        raise ValueError("--workers must be positive")
    for filename in OUTPUT_NAMES:
        path = output_dir / filename
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"refusing to overwrite {path}")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        folders = list(executor.map(_scan_folder, paths))
    report = {
        "by_driver": _rows(folders, "driver"),
        "by_segment": _rows(folders, "segment"),
        "unknown_segments": {
            str(path): folder.unknown_reason
            for path, folder in zip(paths, folders, strict=True)
            if folder.unknown_reason is not None
        },
    }
    _write_tables(output_dir, report)
    return report


def main() -> int:
    """Run the fall-rate CLI for the requested collect folders."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_directory_arguments(parser)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int)
    arguments = parser.parse_args()
    directories = collect_directories(parser, arguments)
    try:
        report = write_fall_rates(directories, arguments.out, workers=arguments.workers)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for directory, reason in report["unknown_segments"].items():
        print(f"{directory}: segment attribution unknown ({reason})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
