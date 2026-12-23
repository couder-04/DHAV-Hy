r"""Rerun the standard report on the design reference cases and diff it with their CSVs.

Usage (one case or step per process keeps memory low)::

    python -m deep.standard_report.check_reference data --steps priors ridge \\
        --data /path/data_s2/s2_32k --folders s2_collect_5399_full \\
        --split split.json --reference out/smoke --out /tmp/check

Every numeric column the reference has is compared; the case fails when a
row count or a text cell differs, or when ``|a - b| / max(1, |b|)`` exceeds
the tolerance (default 1e-6). Exit code 1 on any failure.
"""

import argparse
import sys
from pathlib import Path

from deep.standard_report.csv_diff import DEFAULT_TOLERANCE, TableDiff, compare_tables
from deep.standard_report.data_steps import (
    DATA_STEP_TABLES,
    DATA_STEPS,
    DataStepOptions,
    run_data_steps,
)
from deep.standard_report.episode_source import EpisodeSource, SourceOptions, collect_folders
from deep.standard_report.reference_details import compare_archive, compare_diagnostics
from deep.standard_report.repredict import CheckpointOptions
from deep.standard_report.run_tables import write_run_tables
from deep.standard_report.screen_head_groups import HEAD_GROUP_SETS
from deep.standard_report.step4 import SCORE_TABLES, ScoreOptions, score_run

MAX_PRINTED_PROBLEMS = 5


def compare_folder(
    out_dir: Path,
    reference_dir: Path,
    table_names: list[str],
    ignored_columns: tuple[str, ...] = (),
) -> list[TableDiff]:
    """Diff each named table and flag a missing file on either side."""
    diffs = []
    for table_name in table_names:
        reference_path = reference_dir / table_name
        if not reference_path.exists():
            diffs.append(TableDiff(table_name, problems=["reference missing"]))
            continue
        produced_path = out_dir / table_name
        if not produced_path.exists():
            diffs.append(TableDiff(table_name, problems=["not produced"]))
            continue
        diffs.append(compare_tables(produced_path, reference_path, ignored_columns))
    return diffs


def check_runs(arguments: argparse.Namespace) -> list[TableDiff]:
    """Rebuild both run tables and compare all reference columns."""
    head_groups = HEAD_GROUP_SETS[arguments.head_groups]
    write_run_tables(
        arguments.runs,
        arguments.out,
        head_groups=head_groups,
        summary_path=arguments.screen_summary,
    )
    table_names = ["runs.csv", "head_gains.csv"]
    ignored_columns = tuple(arguments.ignore_columns)
    return compare_folder(arguments.out, arguments.reference, table_names, ignored_columns)


def print_diffs(diffs: list[TableDiff], tolerance: float) -> bool:
    """Print one line per table and return True when every table passes."""
    is_all_passing = bool(diffs)
    for diff in diffs:
        is_passing = diff.is_passing(tolerance)
        is_all_passing &= is_passing
        status = "pass" if is_passing else "FAIL"
        print(
            f"{status} {diff.name}: max_abs_diff={diff.max_abs_diff:.3e} "
            f"max_scaled_diff={diff.max_scaled_diff:.3e} problems={len(diff.problems)}"
        )
        for problem in diff.problems[:MAX_PRINTED_PROBLEMS]:
            print(f"    {problem}")
    if not diffs:
        print("FAIL: no reference table found to compare")
    return is_all_passing


def check_data(arguments: argparse.Namespace) -> list[TableDiff]:
    """Run the data steps on the reference folders and diff their tables."""
    folders = collect_folders(arguments.data, arguments.folders)
    source = EpisodeSource(SourceOptions(arguments.split, folders))
    options = DataStepOptions(worker_count=arguments.workers)
    run_data_steps(source, arguments.out, arguments.steps, options)
    table_names = [name for step in arguments.steps for name in DATA_STEP_TABLES[step]]
    return compare_folder(arguments.out, arguments.reference, table_names)


def check_step4(arguments: argparse.Namespace) -> list[TableDiff]:
    """Rerun checkpoint or saved-prediction scoring on the given reference case."""
    folders = collect_folders(arguments.data, arguments.folders)
    source = EpisodeSource(SourceOptions(arguments.split, folders))
    options = ScoreOptions(CheckpointOptions(arguments.device, arguments.batch), arguments.prior)
    score_run(arguments.run, arguments.out, source, options)
    tables = list(SCORE_TABLES[:3])
    if (arguments.reference / SCORE_TABLES[3]).exists():
        tables.append(SCORE_TABLES[3])
    diffs = compare_folder(arguments.out, arguments.reference, tables)
    for archive in sorted(arguments.reference.glob("*_episode_sums.npz")):
        diffs.append(compare_archive(arguments.out / archive.name, archive))
    summary = arguments.reference / "repredict_summary.json"
    if summary.is_file():
        diffs.append(compare_diagnostics(arguments.out / summary.name, summary))
    return diffs


def _data_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", type=Path, required=True, help="Root with s2_collect_* folders")
    parser.add_argument("--folders", nargs="+", help="Collect folder names (default: all)")
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="Folder of reference CSVs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(1,), default=1)


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser with one sub-command per reference case."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    cases = parser.add_subparsers(dest="case", required=True)
    data = cases.add_parser("data", help="priors, label_stats and baselines")
    data.add_argument("--steps", nargs="+", choices=list(DATA_STEPS), default=list(DATA_STEPS))
    _data_arguments(data)
    data.set_defaults(check=check_data)
    runs = cases.add_parser("runs", help="runs.csv and head_gains.csv")
    runs.add_argument("--runs", type=Path, required=True, help="Run or job folder")
    runs.add_argument("--head-groups", choices=list(HEAD_GROUP_SETS), default="screen_812102")
    runs.add_argument("--screen-summary", type=Path, help="Screen summary, when saved elsewhere")
    runs.add_argument("--reference", type=Path, required=True, help="Folder of reference CSVs")
    runs.add_argument(
        "--ignore-columns",
        nargs="+",
        default=[],
        help="Reference columns to skip, e.g. tallies whose screen summary is not on disk",
    )
    runs.add_argument("--out", type=Path, required=True)
    runs.add_argument("--workers", type=int, choices=(1,), default=1)
    runs.set_defaults(check=check_runs)
    scores = cases.add_parser("step4", help="slices, events and event windows")
    _data_arguments(scores)
    scores.add_argument("--run", type=Path, required=True)
    scores.add_argument("--prior", type=Path, required=True)
    scores.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    scores.add_argument("--batch", type=int, default=16)
    scores.set_defaults(check=check_step4)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one reference case; return 0 when every table matches."""
    arguments = build_parser().parse_args(argv)
    diffs = arguments.check(arguments)
    return 0 if print_diffs(diffs, arguments.tolerance) else 1


if __name__ == "__main__":
    sys.exit(main())
