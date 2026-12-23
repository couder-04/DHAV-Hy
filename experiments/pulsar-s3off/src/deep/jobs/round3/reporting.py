"""Dispatch best-checkpoint reports and write atomic round 3 job tables."""

import os
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from deep.jobs.round2.gpu_pool import RunTask
from deep.jobs.round2.pairing import scored_runs
from deep.jobs.round2.reports import ReportQueue, report_command
from deep.jobs.round3.gate import best_timing, read_object
from deep.jobs.round3.settings import JobSettings, affinity_command
from deep.standard_report.pairwise import write_pairwise
from deep.standard_report.run_tables import last_update_line
from deep.standard_report.tables_io import write_csv
from deep.training.checkpoint_io import atomic_json

PAIR_CANDIDATES = ("N2", "N3", "N4")


def pairing_map(arm_names: Iterable[str]) -> dict[str, str]:
    """Map scored N2, N3, and N4 families to the matched N1 seeds."""
    names = set(arm_names)
    return {arm: "N1" for arm in PAIR_CANDIDATES if arm in names and "N1" in names}


def queue_run_report(queue: ReportQueue, settings: JobSettings, run_dir: Path) -> None:
    """Submit a pinned nice-19 report using only the best-checkpoint validation files."""
    root = settings.workers.out / "report"
    destination = root / "runs" / run_dir.name
    name = f"run:{run_dir.name}"
    if (destination / "repredict_summary.json").is_file():
        queue.results[name] = 0
        return
    best = run_dir / "best"
    if not (best / "DONE.json").is_file():
        queue.results[name] = 1
        return
    command = report_command(settings.workers, best, destination, ("runs", "step4"))
    command[2] = "deep.jobs.round3.report_worker"
    queue.submit(
        name,
        affinity_command(settings.report_cores, command),
        root / "logs" / f"{run_dir.name}.log",
    )


def run_row(task: RunTask, status: dict, gate: dict | None) -> dict[str, Any]:
    """Build one job row with observed training metadata, if available."""
    done = read_object(task.run_dir / "DONE.json")
    done.update(read_object(task.run_dir / "summary.json"))
    final = last_update_line(task.run_dir / "metrics.jsonl")
    timing = best_timing(done, final)
    return {
        "job_id": status.get("job_id"),
        "run": task.name,
        "status": status["status"],
        "exit_code": status.get("exit_code"),
        "wall_time_s": status.get("wall_time_s"),
        "updates_per_s": final.get("updates_per_s"),
        **vars(timing),
        "spike_heads": done.get("spike_heads"),
        "expected_s": round(task.expected_s, 1),
        "gate_passed": gate["passed"] if gate else None,
        **{
            f"gate_{name}_passed": result["passed"]
            for name, result in (gate or {}).items()
            # Scalars sit beside the criteria (e.g. exit_code on a failed run, 1 Dec crash).
            if name != "passed" and isinstance(result, dict) and "passed" in result
        },
    }


def _write_pairs(out_dir: Path, completed_names: set[str], staging: Path) -> dict[str, str]:
    runs = [run for run in scored_runs(out_dir / "runs") if run.summary["run"] in completed_names]
    bases = pairing_map(run.summary["arm"] for run in runs)
    # Round 2's wrapper hard-codes own_bases; use its two underlying helpers.
    write_pairwise(staging, runs, bases)
    return bases


def write_job_tables(out_dir: Path, rows: list[dict], details: dict) -> dict[str, str]:
    """Publish runs, paired gains and the summary, with the summary written last."""
    report_dir = out_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    completed = {row["run"] for row in rows if row["status"] == "done"}
    with TemporaryDirectory(prefix=".job-tables-", dir=report_dir) as staging:
        temporary = Path(staging)
        bases = _write_pairs(report_dir, completed, temporary)
        write_csv(temporary / "runs.csv", rows)
        for table in temporary.iterdir():
            table.replace(report_dir / table.name)
    atomic_json(
        out_dir / "report_job_summary.json",
        {"job_id": os.environ.get("SLURM_JOB_ID"), **details, "pairs": bases, "runs": rows},
    )
    return bases
