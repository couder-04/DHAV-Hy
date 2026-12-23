"""Validate collect folders before training.

Usage: python -m deep.data.validate DIR [DIR ...] [--count N]
"""

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import numpy as np

from deep.s2 import targets


def _validate_part(
    part_path: Path, saved_ids: set[int], problems: list[str], truth_count: int
) -> None:
    metadata_path = part_path.with_suffix(".json")
    if not metadata_path.exists():
        problems.append(f"{part_path}: no json")
        return
    with metadata_path.open(encoding="utf-8") as metadata_file:
        entries = json.load(metadata_file)["episodes"]
    expected_ids = {entry["episode"] for entry in entries if "error" not in entry}
    with np.load(part_path) as arrays:
        row_count = len(arrays["t"])
        expected_shapes = {
            "seen": (row_count, 60),
            "clean": (row_count, 60),
            "sent": (row_count, 16),
            "truth": (row_count, truth_count),
            "epi": (row_count,),
        }
        for name, shape in expected_shapes.items():
            if arrays[name].shape != shape:
                problems.append(f"{part_path}: {name} shape {arrays[name].shape}, want {shape}")
        episode_ids = arrays["epi"]
        unique_ids = np.unique(episode_ids)
        part_ids = set(unique_ids.tolist())
        if part_ids - expected_ids:
            problems.append(
                f"{part_path}: frames for episodes not in its json: "
                f"{sorted(part_ids - expected_ids)[:5]}"
            )
        for episode_id in unique_ids:
            time_s = arrays["t"][episode_ids == episode_id]
            if (np.diff(time_s) <= 0).any():
                problems.append(f"{part_path}: episode {episode_id} frames out of order")
    if saved_ids & part_ids:
        problems.append(f"{part_path}: episodes saved twice: {sorted(saved_ids & part_ids)[:5]}")
    saved_ids.update(part_ids)


def _collect_outcomes(
    directory: str, seeds: dict[int, str], problems: list[str]
) -> tuple[int, int]:
    dropped_count = timeout_count = 0
    for metadata_path in map(Path, sorted(glob.glob(f"{directory}/part_*.json"))):
        with metadata_path.open(encoding="utf-8") as metadata_file:
            entries = json.load(metadata_file)["episodes"]
        for entry in entries:
            if "error" in entry:
                dropped_count += 1
                timeout_count += "EpisodeTimeout" in entry["error"]
            elif "seed" in entry:
                seed = entry["seed"]
                if seed in seeds:
                    problems.append(
                        f"{directory}: world seed {seed} also in {seeds[seed]} (duplicate world)"
                    )
                seeds[seed] = f"{directory}#{entry['episode']}"
    return dropped_count, timeout_count


def _settings_signature(metadata: dict[str, Any]) -> tuple[Any, ...]:
    settings = metadata["args"]
    return (
        tuple(Path(driver).name for driver in metadata["drivers"]),
        tuple(metadata["truth_names"]),
        *(
            settings[name]
            for name in ("duration", "cmd_mode", "budget", "delays_always", "actuator")
        ),
    )


def validate(directories: list[str], expected_count: int = 0) -> int:
    """Print collect-folder validation results and return the process status."""
    problems: list[str] = []
    seeds: dict[int, str] = {}
    total_count = 0
    expected_settings = None
    for directory in directories:
        with (Path(directory) / "collect.json").open(encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        settings = _settings_signature(metadata)
        expected_settings = expected_settings or settings
        if settings != expected_settings:
            problems.append(
                f"{directory}: settings differ from {directories[0]}: "
                f"{settings} vs {expected_settings}"
            )
        names = metadata["truth_names"]
        truth_width = len(names)
        if names[: len(targets.RECORDED_HEAD_NAMES)] != targets.RECORDED_HEAD_NAMES or (
            len(names) != len(set(names)) or set(names) - targets.RECORDED_COLUMN_BY_NAME.keys()
        ):
            problems.append(f"{directory}: truth columns differ from the Stage 2 target table")
            truth_width = len(targets.RECORDED_HEAD_NAMES)
        saved_ids: set[int] = set()
        for part_path in map(Path, sorted(glob.glob(f"{directory}/part_*.npz"))):
            _validate_part(part_path, saved_ids, problems, truth_width)
        dropped_count, timeout_count = _collect_outcomes(directory, seeds, problems)
        total_count += len(saved_ids)
        print(
            f"{directory}: {len(saved_ids)} episodes saved, {dropped_count} dropped "
            f"({timeout_count} timeouts), asked {metadata['args']['episodes']}"
        )
    if expected_count and total_count < expected_count:
        problems.append(f"only {total_count} episodes, expected {expected_count}")
    print(
        f"total {total_count} episodes in {len(directories)} folders, "
        f"{len(seeds)} distinct world seeds"
    )
    for problem in problems[:40]:
        print("FAIL", problem)
    print(f"INVALID ({len(problems)} problems)" if problems else "VALID")
    return int(bool(problems))


def main(argv: list[str] | None = None) -> int:
    """Parse the collect validation command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", nargs="+")
    parser.add_argument(
        "--count", type=int, default=0, help="episodes expected in total (0 = no check)"
    )
    options = parser.parse_args(argv)
    return validate(options.dirs, options.count)


if __name__ == "__main__":
    raise SystemExit(main())
