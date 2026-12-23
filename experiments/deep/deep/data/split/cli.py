"""Build a grouped split from the command line."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from deep.data.directory_args import add_directory_arguments, collect_directories
from deep.data.split.builder import SplitOptions, _make_split, training_driver_counts


def _options(arguments: argparse.Namespace) -> SplitOptions:
    if arguments.drop_list is None:
        return SplitOptions(
            seed=arguments.seed,
            heldout=arguments.heldout,
            heldout_drivers=arguments.heldout_drivers,
        )
    from deep.data.cleaning.mass_fix import load_mass_fix  # noqa: PLC0415

    fix = load_mass_fix(arguments.drop_list)
    return SplitOptions(
        seed=arguments.seed,
        heldout=arguments.heldout,
        heldout_drivers=arguments.heldout_drivers,
        drop=fix["drop"],
        drop_source_sha256=fix["sha256"],
    )


def main(argv: list[str] | None = None) -> int:
    """Build the split and print its manifest summary."""
    parser = argparse.ArgumentParser(
        prog="split.py",
        description="Build split.json from raw collect folders.",
        epilog="GAIT_FAMILY must point to the driver-to-family JSON map.",
    )
    add_directory_arguments(parser)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--drop-list", type=Path)
    heldout_options = parser.add_mutually_exclusive_group()
    heldout_options.add_argument("--heldout", help="driver to hold out")
    heldout_options.add_argument("--heldout-drivers", nargs="+", help=argparse.SUPPRESS)
    parser.add_argument(
        "--driver-counts",
        action="store_true",
        help="also print training episodes per driver (to choose a second held-out driver)",
    )
    arguments = parser.parse_args(argv)
    directories = collect_directories(parser, arguments)
    gait_family = os.environ.get("GAIT_FAMILY")
    if not gait_family:
        parser.error("set GAIT_FAMILY to the driver-to-family JSON map")
    if os.path.lexists(arguments.out):
        parser.exit(1, f"output already exists: {arguments.out}\n")
    try:
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".split-", dir=arguments.out.parent) as temporary_directory:
            path = Path(temporary_directory) / "split.json"
            partition, records = _make_split(directories, path, gait_family, _options(arguments))
            os.link(path, arguments.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"split: {error}\n")
    summary = dict(
        episodes=partition["counts"],
        rows=sum(record["steps"] for record in records),
        split_hash=partition["split_hash"],
        out=str(arguments.out),
    )
    if arguments.driver_counts:
        summary["training_driver_counts"] = training_driver_counts(partition, records)
    print(json.dumps(summary))
    return 0
