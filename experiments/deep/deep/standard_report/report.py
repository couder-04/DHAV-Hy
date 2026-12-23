"""Write the standard S2 report at a job's end.

Run tables read JSON only. Data tables stream one episode at a time or spool
labels to disk. Ridge holds one Gram matrix per mask group and worker plus a
300,000-row memory-mapped sample. The one-folder CPU reference used about
47 seconds and 1.3 GiB for ridge and 19 seconds and 1 GiB for h1 Step 4.
Step 4 loads one prediction split at a time or runs padded checkpoint batches.
Each split retains episode sums and the Bernoulli scores used for PR-AUC.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from deep.standard_report.csv_diff import read_rows
from deep.standard_report.data_steps import DATA_STEPS, DataStepOptions, run_data_steps
from deep.standard_report.episode_source import EpisodeSource, SourceOptions, collect_folders
from deep.standard_report.packed_source import PackedEpisodeSource
from deep.standard_report.pairwise import RunScores, graph_bases, write_pairwise
from deep.standard_report.prior_model import Prior
from deep.standard_report.run_tables import (
    find_run_folders,
    read_optional,
    run_identity,
    write_run_tables,
)
from deep.standard_report.step4 import SCORE_TABLES, ScoreOptions, score_run
from deep.standard_report.tables_io import write_csv

REPORT_STEPS = ("runs", *DATA_STEPS, "step4", "pairwise")


@dataclass(frozen=True)
class ReportOptions:
    """Table selection, data-step controls, and same-seed switch-to-base arm mappings."""

    steps: tuple[str, ...] = REPORT_STEPS
    data: DataStepOptions = DataStepOptions(worker_count=1)
    scoring: ScoreOptions = ScoreOptions()
    bases: Mapping[str, str] = field(default_factory=dict)
    head_groups: Mapping[str, str] | None = None
    screen_summary: Path | None = None


def report_source(data: tuple[Path, ...], split_path: Path) -> EpisodeSource:
    """Open a single training pack, raw collect folders, or a root of raw folders."""
    if len(data) == 1:
        root = data[0]
        if (root / "manifest.json").is_file():
            return PackedEpisodeSource(root, split_path)
        folders = collect_folders(root)
        if folders:
            data = folders
    return EpisodeSource(SourceOptions(split_path, data))


def _score_available(
    folder: Path, out_dir: Path, source: EpisodeSource, options: ScoreOptions
) -> list[RunScores]:
    runs = []
    prior_cache: dict[tuple[str, ...], Prior] = {}
    for directory in find_run_folders(folder):
        done = read_optional(directory / "DONE.json")
        if not done.get("guesses"):
            continue
        name = run_identity(directory, folder, done)
        config = read_optional(directory / "config.json")
        score_dir = (
            out_dir if folder == directory else out_dir / "runs" / directory.relative_to(folder)
        )
        summary = score_run(directory, score_dir, source, options, prior_cache=prior_cache)
        summary.update(run=name, variant=config.get("variant"), switch=config.get("switch"))
        runs.append(RunScores(score_dir, summary))
    return runs


def _combine_scores(out_dir: Path, runs: list[RunScores]) -> None:
    for table in SCORE_TABLES:
        rows = []
        for run in runs:
            _, records = read_rows(run.directory / table)
            rows.extend({**record, "run": run.summary["run"]} for record in records)
        write_csv(out_dir / table, rows)


def write_report(
    folder: Path, out_dir: Path, source: EpisodeSource | None, options: ReportOptions
) -> None:
    """Write selected tables. Pairwise scoring uses the Step 4 archives of this invocation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    steps = options.steps
    if "runs" in steps:
        write_run_tables(
            folder, out_dir, head_groups=options.head_groups, summary_path=options.screen_summary
        )
    data_steps = [name for name in steps if name in DATA_STEPS]
    if source is not None:
        data_options = options.data
        if isinstance(source, PackedEpisodeSource):
            data_options = replace(data_options, has_episode_table=False)
        run_data_steps(source, out_dir, data_steps, data_options)
    elif data_steps or "step4" in steps or "pairwise" in steps:
        raise ValueError("Data and split are required for data tables and Step 4")
    if source is not None and ("step4" in steps or "pairwise" in steps):
        runs = _score_available(folder, out_dir, source, options.scoring)
        if not runs or runs[0].directory != out_dir:
            _combine_scores(out_dir, runs)
        if "pairwise" in steps:
            write_pairwise(out_dir, runs, {**graph_bases(runs), **options.bases})
