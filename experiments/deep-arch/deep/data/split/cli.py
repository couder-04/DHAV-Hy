"""Build a grouped split from the command line."""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from deep.data.directory_args import add_directory_arguments, collect_directories
from deep.data.split.builder import (
    SplitOptions,
    _gait_map,
    _make_split,
    build,
    load_split,
    training_driver_counts,
)
from deep.data.split.heldout import SECOND_HELDOUT_RULE, second_heldout_candidates
from deep.data.split.keys import folder_names, scan


def _options(arguments: argparse.Namespace) -> SplitOptions:
    source = load_split(arguments.source_split) if arguments.source_split else None
    options = SplitOptions(
        seed=source["seed"] if source else arguments.seed,
        frac=tuple(source["frac"]) if source else SplitOptions().frac,
        heldout=(
            source["heldout_driver"]
            if source and not arguments.heldout_drivers
            else arguments.heldout
        ),
        heldout_drivers=arguments.heldout_drivers,
        sealed_test_hashes=frozenset(source["test_hashes"]) if source else None,
        source_folders=source["folders"] if arguments.preserve_source_sets else None,
        anchor_sets=(
            source["set_of"] | dict.fromkeys(source["excluded"], "excluded")
            if arguments.preserve_source_sets
            else None
        ),
    )
    if arguments.drop_list is None:
        if source and source.get("drop_source_sha256") and not arguments.preserve_source_sets:
            raise ValueError("source split requires its round-3 --drop-list")
        return options
    from deep.data.cleaning.mass_fix import load_mass_fix  # noqa: PLC0415

    fix = load_mass_fix(arguments.drop_list)
    if source and source.get("drop_source_sha256") != fix["sha256"]:
        raise ValueError("drop list differs from the source split")
    return replace(options, drop=fix["drop"], drop_source_sha256=fix["sha256"])


def _replace_training(options: SplitOptions) -> SplitOptions:
    assert options.anchor_sets is not None
    anchors = {
        key: "excluded" if set_name == "train" else set_name
        for key, set_name in options.anchor_sets.items()
    }
    return replace(options, anchor_sets=anchors)


def choose_second_heldout(
    directories: list[str],
    gait_family: str,
    options: SplitOptions,
    never_heldout: list[str],
    source_split: Path | None = None,
) -> tuple[SplitOptions, dict]:
    """Select the Q9 driver from the source split's training episodes."""
    family_map = _gait_map(gait_family)
    records, folders = scan(directories)
    original = load_split(source_split) if source_split else None
    first_split = original or build(records, folders, family_map, options=options)
    if original and original["folders"] != folders:
        raise ValueError("old raw folders differ from the round-3 source split")
    first = first_split["heldout_driver"]
    counts = training_driver_counts(first_split, records)
    candidates = second_heldout_candidates(counts, {first, *never_heldout})
    if not candidates:
        raise ValueError("no training driver is eligible for the Q9 holdout")
    second = candidates[0]
    trial = replace(options, heldout=None, heldout_drivers=[first, second])
    build(records, folders, family_map, options=trial)
    return trial, dict(
        rule=SECOND_HELDOUT_RULE,
        first=first,
        second=second,
        never_heldout=never_heldout,
        training_driver_counts=counts,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="split.py",
        description="Build split.json from raw collect folders.",
        epilog="GAIT_FAMILY must point to the driver-to-family JSON map.",
    )
    add_directory_arguments(parser)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--drop-list", type=Path)
    parser.add_argument("--source-split", type=Path)
    parser.add_argument("--preserve-source-sets", action="store_true")
    parser.add_argument("--replace-source-training", action="store_true")
    parser.add_argument("--train-dirs", nargs="+", type=Path, default=[])
    parser.add_argument("--validation-dirs", nargs="+", type=Path, default=[])
    heldout_options = parser.add_mutually_exclusive_group()
    heldout_options.add_argument("--heldout", help="driver to hold out")
    heldout_options.add_argument("--heldout-drivers", nargs="+", help=argparse.SUPPRESS)
    parser.add_argument(
        "--second-heldout",
        choices=("fewest-training",),
        help="also hold out the training driver with the fewest episodes (Q9); "
        "the choice is written next to --out as <stem>_heldout_choice.json",
    )
    parser.add_argument(
        "--never-heldout", nargs="*", default=[], help="drivers never held out (c787840)"
    )
    parser.add_argument(
        "--driver-counts",
        action="store_true",
        help="also print training episodes per driver (to choose a second held-out driver)",
    )
    return parser


def _cohort_options(arguments: argparse.Namespace, directories: list[str]) -> SplitOptions:
    options = _options(arguments)
    if arguments.replace_source_training:
        options = _replace_training(options)
    if not (arguments.train_dirs or arguments.validation_dirs):
        return options
    paths = [Path(directory).resolve() for directory in directories]
    names = dict(zip(paths, folder_names(directories), strict=True))
    return replace(
        options,
        train_folders=frozenset(names[path.resolve()] for path in arguments.train_dirs),
        validation_folders=frozenset(names[path.resolve()] for path in arguments.validation_dirs),
    )


def _check_arguments(parser: argparse.ArgumentParser, arguments: argparse.Namespace) -> None:
    if arguments.second_heldout and arguments.heldout_drivers:
        parser.error("--second-heldout chooses the second driver; do not list --heldout-drivers")
    if arguments.preserve_source_sets and (not arguments.source_split or arguments.second_heldout):
        parser.error("--preserve-source-sets needs --source-split and fixed held-out drivers")
    if arguments.replace_source_training and not (
        arguments.preserve_source_sets and arguments.train_dirs
    ):
        parser.error("--replace-source-training needs --preserve-source-sets and --train-dirs")


def main(argv: list[str] | None = None) -> int:
    """Build the split and print its manifest summary."""
    parser = _parser()
    arguments = parser.parse_args(argv)
    directories = collect_directories(parser, arguments)
    gait_family = os.environ.get("GAIT_FAMILY")
    if not gait_family:
        parser.error("set GAIT_FAMILY to the driver-to-family JSON map")
    if os.path.lexists(arguments.out):
        parser.exit(1, f"output already exists: {arguments.out}\n")
    _check_arguments(parser, arguments)
    try:
        options, choice = _cohort_options(arguments, directories), None
        if arguments.second_heldout:
            options, choice = choose_second_heldout(
                directories, gait_family, options, arguments.never_heldout, arguments.source_split
            )
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".split-", dir=arguments.out.parent) as temporary_directory:
            path = Path(temporary_directory) / "split.json"
            partition, records = _make_split(directories, path, gait_family, options)
            if options.validation_folders and not any(
                record["motor_changed"]
                and record["folder"] in options.validation_folders
                and record["key"] in partition["sets"]["val_score"]
                for record in records
            ):
                raise ValueError("C4 validation requires a recorded mid-run motor change")
            for folder in options.train_folders:
                if not any(key.rsplit("/", 2)[0] == folder for key in partition["sets"]["train"]):
                    raise ValueError(f"training cohort folder {folder} contributes no episodes")
            if choice is not None:
                receipt = Path(temporary_directory) / "choice.json"
                receipt.write_text(json.dumps(choice, indent=1), encoding="utf-8")
                receipt.replace(
                    arguments.out.with_name(arguments.out.stem + "_heldout_choice.json")
                )
            os.link(path, arguments.out)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"split: {error}\n")
    summary = dict(
        episodes=partition["counts"],
        rows=sum(record["steps"] for record in records),
        split_hash=partition["split_hash"],
        out=str(arguments.out),
    )
    if choice is not None:
        summary["heldout_choice"] = {name: choice[name] for name in ("first", "second")}
    if arguments.driver_counts:
        summary["training_driver_counts"] = training_driver_counts(partition, records)
    print(json.dumps(summary))
    return 0
