"""Write a pack from the command line."""

import argparse
import json
from pathlib import Path

from deep.data.episodes import file_sha256
from deep.data.pack.writer import PackWriter


def main(argv: list[str] | None = None) -> int:
    """Write the pack and print its manifest summary."""
    parser = argparse.ArgumentParser(
        prog="pack.py",
        description="Pack the split and seal the test episodes in a separate shard.",
    )
    parser.add_argument("--dirs", required=True, help="comma-separated collect folders")
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True, type=Path)
    arguments = parser.parse_args(argv)
    directories = [directory for directory in arguments.dirs.split(",") if directory]
    if not directories:
        parser.error("--dirs needs at least one collect folder")
    try:
        arguments.out.mkdir(parents=True)
        manifest = PackWriter(directories, arguments.split, arguments.out).write()
    except (OSError, ValueError) as error:
        parser.exit(1, f"pack: {error}\n")
    path = arguments.out / "manifest.json"
    print(
        json.dumps(
            dict(
                episodes={name: counts["episodes"] for name, counts in manifest["counts"].items()},
                rows=manifest["rows"],
                split_hash=manifest["split_hash"],
                manifest=str(path),
                manifest_sha256=file_sha256(path),
            )
        )
    )
    return 0
