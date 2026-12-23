"""Pair each switch with its own base from the per-run step 4 folders, without re-scoring."""

import csv
import json
from pathlib import Path

from deep.standard_report.pairwise import RunScores, write_pairwise


def scored_runs(report_runs_dir: Path) -> list[RunScores]:
    """Return every per-run step 4 folder that wrote its repredict summary."""
    runs = []
    for summary_path in sorted(report_runs_dir.glob("*/repredict_summary.json")):
        with open(summary_path) as file:
            runs.append(RunScores(summary_path.parent, json.load(file)))
    return runs


def own_bases(runs: list[RunScores]) -> dict[str, str]:
    """Map `<arch>_<tag>` to `<arch>_base` for every arm whose base was scored too."""
    arms = {run.summary["arm"] for run in runs}
    bases = {}
    for arm in arms:
        architecture, _, tag = arm.rpartition("_")
        if tag != "base" and f"{architecture}_base" in arms:
            bases[arm] = f"{architecture}_base"
    return bases


def write_job_pairwise(report_runs_dir: Path, out_dir: Path) -> dict[str, str]:
    """Write pairwise.csv and wins.csv (2-SE rule, 3 seeds) of the scored runs; return the pairs."""
    runs = scored_runs(report_runs_dir)
    bases = own_bases(runs)
    out_dir.mkdir(parents=True, exist_ok=True)
    if bases:
        write_pairwise(out_dir, runs, bases)
    return bases


def arms_without_clear_win(wins_path: Path) -> list[str]:
    """Return switch arms with three seeds and no head that wins on all three (fill item 1).

    The brief says "within 2 SE of its base"; with one row per head and slice, the job reads it as:
    no head wins on all three seeds (open question in REPORTS.md).
    """
    if not wins_path.exists():
        return []
    has_win: dict[str, bool] = {}
    with open(wins_path) as file:
        for row in csv.DictReader(file):
            if row["seeds_present"] != "3" or row["all_three_seeds_win"] == "":
                continue
            is_win = row["all_three_seeds_win"] == "True"
            has_win[row["arm"]] = has_win.get(row["arm"], False) or is_win
    return sorted(arm for arm, is_win in has_win.items() if not is_win)
