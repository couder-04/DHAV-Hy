"""Write a pack from the command line."""

import argparse
import json
from pathlib import Path

from deep.data.directory_args import add_directory_arguments, collect_directories
from deep.data.episodes import file_sha256
from deep.data.pack.writer import PackWriter


def main(argv: list[str] | None = None) -> int:
    """Write the pack and print its manifest summary."""
    parser = argparse.ArgumentParser(
        prog="pack.py",
        description="Pack the split and seal the test episodes in a separate shard.",
    )
    add_directory_arguments(parser)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--label-fix", type=Path)
    parser.add_argument(
        "--offline-labels",
        nargs="*",
        default=[],
        help="label sets rebuilt from recorded columns into the new pack (grip_change)",
    )
    arguments = parser.parse_args(argv)
    directories = collect_directories(parser, arguments)
    try:
        arguments.out.mkdir(parents=True)
        manifest = PackWriter(
            directories,
            arguments.split,
            arguments.out,
            label_fix=arguments.label_fix,
            offline_labels=arguments.offline_labels,
        ).write()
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
