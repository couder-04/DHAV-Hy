"""Build the round 2 reports after the training: missing per-run tables, then the job tables.

usage: python -m deep.jobs.round2.report_job --pack DIR --split split.json --out JOB_DIR
           [--workers 16]
Runs on a CPU node (param/s2_round2_reports.sbatch). Per-run reports already written (with
repredict_summary.json) are kept; the rest run in parallel. Then: runs.csv / head_gains.csv of the
main and fill runs, pairwise.csv / wins.csv per switch against its own base (2-SE rule, 3 seeds),
and the long-run stress tables of every run merged into one file each.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from deep.jobs.round2.pairing import write_job_pairwise
from deep.jobs.round2.reports import ReportQueue, report_command
from deep.jobs.round2.settings import JobSettings

LONG_RUN_TABLES = ("long_run_state_norm.csv", "long_run_gain_blocks.csv")


def finished_runs(folder: Path) -> list[Path]:
    """Return the run folders whose DONE.json says done."""
    runs = []
    for done_path in sorted(folder.glob("*/DONE.json")):
        with open(done_path) as file:
            if json.load(file).get("status") == "done":
                runs.append(done_path.parent)
    return runs


def submit_missing(queue: ReportQueue, settings: JobSettings, kind: str) -> list[str]:
    """Queue a per-run report for each finished run of runs/ or fill_runs/ that has none."""
    queued = []
    for run_dir in finished_runs(settings.out / kind):
        out_dir = settings.out / "report" / kind / run_dir.name
        if (out_dir / "repredict_summary.json").exists():
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        command = report_command(settings, run_dir, out_dir, ("runs", "step4"))
        queue.submit(f"{kind}:{run_dir.name}", command, out_dir / "report.log")
        queued.append(run_dir.name)
    return queued


def merge_long_run_tables(out: Path) -> dict[str, int]:
    """Concatenate every fill_long_run/<run>/<table> into report/job/<table> with a run column."""
    counts = {}
    for table in LONG_RUN_TABLES:
        rows = []
        for path in sorted((out / "fill_long_run").glob(f"*/{table}")):
            with open(path) as file:
                rows += [{"run": path.parent.name, **row} for row in csv.DictReader(file)]
        target = out / "report" / "job" / table
        target.parent.mkdir(parents=True, exist_ok=True)
        if rows:
            with open(target, "w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        counts[table] = len(rows)
    return counts


def main(argv: list[str] | None = None) -> int:
    """Build the reports; return 0 when every report command exited 0."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("--pack", "--split", "--out"):
        parser.add_argument(name, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=16)
    arguments = parser.parse_args(argv)
    settings = JobSettings(
        pack=arguments.pack.resolve(), split=arguments.split.resolve(),
        out=arguments.out.resolve(), devices=(), cpu_count=0, walltime_end_s=0.0,
        python=sys.executable, report_workers=arguments.workers,
    )  # fmt: skip
    start_s = time.time()
    queue = ReportQueue(settings)
    queued = {kind: submit_missing(queue, settings, kind) for kind in ("runs", "fill_runs")}
    print(json.dumps({"queued": {kind: len(names) for kind, names in queued.items()}}), flush=True)
    results = queue.wait()
    for kind, name in (("runs", "job"), ("fill_runs", "fill")):
        folder = settings.out / "report" / name
        command = report_command(settings, settings.out / kind, folder, ("runs",))
        queue.submit(f"tables:{name}", command, folder / "report.log")
    results.update(queue.wait())
    pairs = write_job_pairwise(settings.out / "report" / "runs", settings.out / "report" / "job")
    summary = dict(
        reports=results,
        failed=sorted(name for name, code in results.items() if code != 0),
        pairs=pairs,
        long_run_rows=merge_long_run_tables(settings.out),
        elapsed_s=round(time.time() - start_s, 1),
    )
    with open(settings.out / "report" / "report_job_summary.json", "w") as file:
        json.dump(summary, file, indent=1)
    print(json.dumps({key: summary[key] for key in ("failed", "long_run_rows", "elapsed_s")}))
    return 0 if not summary["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
