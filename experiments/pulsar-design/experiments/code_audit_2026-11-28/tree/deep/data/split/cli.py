"""Build a grouped split from the command line."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from deep.data.split.builder import SplitOptions, _make_split


def main(argv: list[str] | None = None) -> int:
    """Build the split and print its manifest summary."""
    parser = argparse.ArgumentParser(
        prog="split.py",
        description="Build split.json from raw collect folders.",
        epilog="GAIT_FAMILY must point to the driver-to-family JSON map.",
    )
    parser.add_argument("--dirs", required=True, help="comma-separated collect folders")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", default=0, type=int)
    arguments = parser.parse_args(argv)
    directories = [directory for directory in arguments.dirs.split(",") if directory]
    if not directories:
        parser.error("--dirs needs at least one collect folder")
    gait_family = os.environ.get("GAIT_FAMILY")
    if not gait_family:
        parser.error("set GAIT_FAMILY to the driver-to-family JSON map")
    if os.path.lexists(arguments.out):
        parser.exit(1, f"output already exists: {arguments.out}\n")
    try:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".split-", dir=arguments.out.parent) as temporary_directory:
            path = Path(temporary_directory) / "split.json"
            partition, records = _make_split(
                directories, path, gait_family, SplitOptions(seed=arguments.seed)
            )
            os.link(path, arguments.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"split: {error}\n")
    print(
        json.dumps(
            dict(
                episodes=partition["counts"],
                rows=sum(record["steps"] for record in records),
                split_hash=partition["split_hash"],
                out=str(arguments.out),
            )
        )
    )
    return 0
