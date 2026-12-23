"""Summarize fall times and usable steps in one collect folder.

Usage: python -m deep.data.falls_summary OUT_DIR SECONDS_TAKEN WORKERS
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from deep.data import episodes


def _episode_rows(data: episodes.Data) -> NDArray[np.float64]:
    """Return float64 rows of driver, hardness, fall flag, seconds, and ticks."""
    world_columns = {name: index for index, name in enumerate(data.world_names)}
    world_by_episode = {
        int(episode_id): world
        for episode_id, world in zip(data.world_epi, data.worlds, strict=False)
    }
    rows = []
    for start, stop in episodes.episode_slices(data.epi):
        first_bad_tick, _ = episodes.first_bad(data.truth[start:stop])
        has_cut = first_bad_tick is not None
        world = world_by_episode[int(data.epi[start])]
        rows.append(
            (
                int(world[world_columns["driver"]]),
                int(world[world_columns["k_hard"]]) if "k_hard" in world_columns else -1,
                has_cut,
                float(
                    data.t[start + first_bad_tick]
                    if first_bad_tick is not None
                    else data.t[stop - 1]
                ),
                first_bad_tick if first_bad_tick is not None else stop - start,
            )
        )
    return np.array(rows, dtype=float)


def _print_causes(directory: str) -> None:
    entries = []
    for part_path in glob.glob(f"{directory}/part_*.json"):
        with Path(part_path).open(encoding="utf-8") as part_file:
            entries.extend(json.load(part_file)["episodes"])
    with_causes = [entry for entry in entries if "error" not in entry and "t_tilt" in entry]
    if not with_causes:
        return
    tilt_count = sum(entry["t_tilt"] is not None for entry in with_causes)
    low_only_count = sum(
        entry["t_tilt"] is None and entry["t_low_clearance"] is not None for entry in with_causes
    )
    warning_count = sum(
        any(count > 0 for count in entry["mj_warnings"].values()) for entry in with_causes
    )
    short_count = sum(entry["ticks"] < 0.95 * entry["ticks_expected"] for entry in with_causes)
    error_count = sum("error" in entry for entry in entries)
    print(
        f"causes: tilt > 1 rad {tilt_count}, low clearance only {low_only_count}, "
        f"MuJoCo warnings {warning_count}, short rollout {short_count}, errors/timeouts "
        f"{error_count}  ({len(with_causes)} of {len(entries)} with cause fields)"
    )


def summarize(directory: str, elapsed_s: float, worker_count: int) -> None:
    """Print fall counts, throughput, and recorded failure causes."""
    with (Path(directory) / "collect.json").open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    duration_s = metadata["args"]["duration"]
    drivers = [Path(driver).name for driver in metadata["drivers"]]
    data = episodes.load([directory])
    rows = _episode_rows(data)
    saved_count, requested_count = len(rows), metadata["args"]["episodes"]
    has_fallen = rows[:, 2] > 0
    print(
        f"episodes saved {saved_count} of {requested_count} asked "
        f"({requested_count - saved_count} dropped)"
    )
    print(
        f"time {elapsed_s:.0f} s on {worker_count} workers: "
        f"{saved_count / elapsed_s * 60:.1f} episodes/min, "
        f"{saved_count / elapsed_s * 60 / worker_count:.2f} per worker per min "
        f"({duration_s:.0f} s episodes)"
    )
    median_time_s = np.median(rows[has_fallen, 3]) if has_fallen.any() else 0
    print(
        f"fell {has_fallen.sum():.0f}/{saved_count} = {has_fallen.mean():.1%}; "
        f"time to fall median {median_time_s:.1f} s; "
        f"usable steps {rows[:, 4].sum() / max(len(data.t), 1):.1%} of recorded"
    )
    print(
        "by driver:  "
        + "  ".join(
            f"{driver} {has_fallen[rows[:, 0] == index].sum():.0f}/{(rows[:, 0] == index).sum()}"
            for index, driver in enumerate(drivers)
        )
    )
    for lower, upper in ((0, 4), (5, 8), (9, 12), (13, 16)):
        in_range = (rows[:, 1] >= lower) & (rows[:, 1] <= upper)
        print(
            f"k_hard {lower:2d}-{upper:2d}: fell {has_fallen[in_range].sum():.0f}/{in_range.sum()}"
            + (f" = {has_fallen[in_range].mean():.0%}" if in_range.any() else "")
        )
    _print_causes(directory)


def main(argv: list[str] | None = None) -> None:
    """Run the fall summary with the original three positional arguments."""
    arguments = sys.argv[1:] if argv is None else argv
    summarize(arguments[0], float(arguments[1]), int(arguments[2]))


if __name__ == "__main__":
    main()
