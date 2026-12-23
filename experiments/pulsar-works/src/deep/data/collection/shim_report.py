"""Collection report: shim-saturated episodes per D77 speed band (Q1, D109).

    python -m deep.data.collection.shim_report --dirs A,B --out shim_report.json

An episode's band is the band of its largest |commanded vx|; saturated
ticks are also counted by the band of the command at that tick.
"""

import argparse
import glob
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from deep.data.collection.shim_saturation import SPEED_BAND_NAMES, speed_band_of
from deep.data.directory_args import add_directory_arguments, collect_directories


def shimmed_episodes(directories: Sequence[str | Path]) -> Iterable[dict[str, Any]]:
    """Yield the metadata of every recorded episode that ran with the driver shim."""
    for directory in directories:
        for part_path in sorted(glob.glob(f"{directory}/part_*.json")):
            with open(part_path, encoding="utf-8") as part_file:
                part = json.load(part_file)
            for episode in part["episodes"]:
                if episode.get("driver_shim") is True and "shim_saturated" in episode:
                    yield episode


def shim_report(episodes: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Count shim episodes, saturated episodes and saturated ticks per band.

    Returns
    -------
    dict
        ``bands``: {band name: {episodes, saturated_episodes,
        saturated_share, saturated_ticks}} and the totals.
    """
    rows = {
        name: {"episodes": 0, "saturated_episodes": 0, "saturated_ticks": 0}
        for name in SPEED_BAND_NAMES
    }
    for episode in episodes:
        band = SPEED_BAND_NAMES[speed_band_of(episode["shim_max_command_m_s"])]
        rows[band]["episodes"] += 1
        rows[band]["saturated_episodes"] += int(episode["shim_saturated"])
        for tick_band, tick_count in episode["shim_saturated_ticks_by_band"].items():
            rows[tick_band]["saturated_ticks"] += tick_count
    for row in rows.values():
        row["saturated_share"] = (
            row["saturated_episodes"] / row["episodes"] if row["episodes"] else None
        )
    return {
        "bands": rows,
        "episodes": sum(row["episodes"] for row in rows.values()),
        "saturated_episodes": sum(row["saturated_episodes"] for row in rows.values()),
        "band_rule": "episode: largest |commanded vx|; ticks: command of the tick (D77 bands)",
    }


def main(argv: list[str] | None = None) -> int:
    """Write the shim report for the given collect folders and print it."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_directory_arguments(parser)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args(argv)
    report = shim_report(shimmed_episodes(collect_directories(parser, arguments)))
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({"episodes": report["episodes"], "saturated": report["saturated_episodes"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
