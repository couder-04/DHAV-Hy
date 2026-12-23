"""The round 2 job's CPU reports: data tables once, per-run tables, the job tables at the end.

All of them call `python -m deep.standard_report` (D26: the same code after every training) in
their own processes, so a failing report never stops the training.
"""

import csv
import json
import os
import subprocess
from collections import deque
from pathlib import Path

from deep.jobs.round2.settings import JobSettings

# 812964 (27 Nov): an unlimited report used ~12 cores via BLAS and starved the training of CPU.
REPORT_THREADS = 4
REPORT_NICENESS = 19
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
DATA_STEPS = ("priors", "label_stats", "kinematic", "hand_stores", "ridge")
REFERENCE_STEPS = ("priors", "label_stats", "kinematic", "hand_stores", "ridge")


def report_command(
    settings: JobSettings, folder: Path, out_dir: Path, steps: tuple[str, ...]
) -> list[str]:
    """Return the standard report command for a run or job folder."""
    command = [
        settings.python,
        "-m",
        "deep.standard_report",
        str(folder),
        "--out",
        str(out_dir),
        "--data",
        str(settings.pack),
        "--split",
        str(settings.split),
        "--device",
        "cpu",
        "--steps",
        *steps,
    ]
    prior = settings.out / "report" / "data" / "priors.csv"
    if "step4" in steps and prior_covers(prior, folder / "DONE.json"):
        command += ["--prior", str(prior)]
    return command


def prior_covers(prior_path: Path, done_path: Path) -> bool:
    """Return True when the job's priors.csv has every guess of the run (else step 4 fits one)."""
    if not prior_path.exists() or not done_path.exists():
        return False
    with open(prior_path) as file:
        heads = {row["head"] for row in csv.DictReader(file)}
    with open(done_path) as file:
        return set(json.load(file).get("guesses", [])) <= heads


def data_table_command(settings: JobSettings) -> list[str]:
    """Return the once-per-job data tables (prior, label stats, baselines) on the same split."""
    data = settings.collect_root or settings.pack
    return [
        settings.python,
        "-m",
        "deep.standard_report",
        str(settings.out / "runs"),
        "--out",
        str(settings.out / "report" / "data"),
        "--data",
        str(data),
        "--split",
        str(settings.split),
        "--steps",
        *DATA_STEPS,
        "--workers",
        "4",
    ]


def reference_command(settings: JobSettings) -> list[str] | None:
    """Return the full-data match against the design session's CSVs, or None without inputs."""
    if settings.reference_dir is None or settings.collect_root is None:
        return None
    return [
        settings.python,
        "-m",
        "deep.standard_report.check_reference",
        "data",
        "--data",
        str(settings.collect_root),
        "--split",
        str(settings.reference_dir / "split.json"),
        "--reference",
        str(settings.reference_dir),
        "--out",
        str(settings.out / "report" / "reference_match"),
        "--steps",
        *REFERENCE_STEPS,
    ]


def pair_arguments(run_names: list[str]) -> list[str]:
    """Return `--pair ARM_TAG=ARM_base` for every switch or control whose base is in the job."""
    arms = {name.rsplit("_s", 1)[0] for name in run_names}
    pairs = []
    for arm in sorted(arms):
        architecture, _, tag = arm.rpartition("_")
        base = f"{architecture}_base"
        if tag != "base" and base in arms:
            pairs += ["--pair", f"{arm}={base}"]
    return pairs


class ReportQueue:
    """Run report commands on the CPU, at most `workers` at a time, in submission order."""

    def __init__(self, settings: JobSettings) -> None:
        self.settings = settings
        self.pending: deque[tuple[str, list[str], Path]] = deque()
        self.running: list[tuple[str, subprocess.Popen]] = []
        self.results: dict[str, int] = {}

    def submit(self, name: str, command: list[str], log_path: Path) -> None:
        """Queue one report; it starts when a worker is free."""
        self.pending.append((name, command, log_path))
        self.pump()

    def submit_run(self, run_dir: Path) -> None:
        """Queue the per-run tables (run table and step 4 slices) of a finished run."""
        out_dir = self.settings.out / "report" / "runs" / run_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        command = report_command(self.settings, run_dir, out_dir, ("runs", "step4"))
        self.submit(f"run:{run_dir.name}", command, out_dir / "report.log")

    def pump(self) -> None:
        """Collect finished reports and start queued ones."""
        for name, process in list(self.running):
            if process.poll() is not None:
                self.results[name] = process.returncode
                self.running.remove((name, process))
        while self.pending and len(self.running) < self.settings.report_workers:
            name, command, log_path = self.pending.popleft()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "a") as log:
                process = subprocess.Popen(
                    ["nice", "-n", str(REPORT_NICENESS), *command],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, **{name: str(REPORT_THREADS) for name in THREAD_VARIABLES}},
                )
            self.running.append((name, process))

    def wait(self) -> dict[str, int]:
        """Block until every queued report ended; return {name: exit code}."""
        while self.pending or self.running:
            self.pump()
            if self.running:
                self.running[0][1].wait()
        return self.results
