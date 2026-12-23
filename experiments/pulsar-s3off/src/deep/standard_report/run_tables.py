"""Tables runs.csv (one row per run) and head_gains.csv (one row per run and head).

Sources per run folder: the trainer's ``DONE.json`` (status, updates, weights,
best val_fit, c_k, dropped blow-up episodes) and the last ``{"update": ...}``
line of ``metrics.jsonl`` (final val_fit score, per-head gain, speed, GPU
memory). The better / tie / worse tallies against the reference arm come from
the job's ``screen_summary.json`` (``compare_vs_ref``) when the job folder has
one; otherwise those cells stay empty. Cheap: reads JSON only.
"""

import json
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from deep.s2 import targets
from deep.standard_report.tables_io import read_json, write_csv

DONE_FILE = "DONE.json"
METRICS_FILE = "metrics.jsonl"
SCREEN_SUMMARY_FILE = "screen_summary.json"
TALLY_METRICS = ("nll_gain", "r2", "logloss")
# Tally keys of deep.training.experiments.compare: A = this run better, B = reference better.
TALLY_OUTCOMES = {"better": "A", "tie": "tie", "worse": "B"}
TALLY_COLUMNS = tuple(
    f"{metric.split('_')[0]}_{outcome}" for metric in TALLY_METRICS for outcome in TALLY_OUTCOMES
)


@dataclass(frozen=True)
class RunRecord:
    """What the tables need from one run folder."""

    name: str
    done: dict
    last_metrics: dict
    tallies: object
    calibration: dict | None = None
    report: dict | None = None


def read_optional(path: Path) -> dict:
    """Return the JSON object at a path, or an empty object for a missing sidecar."""
    return read_json(path) if path.is_file() else {}


def find_run_folders(folder: Path) -> list[Path]:
    """Return ``folder`` when it is a run, else every run below it (sorted by name)."""
    if is_run(folder):
        return [folder]
    candidates = {
        path.parent
        for name in (DONE_FILE, METRICS_FILE, "calibration.json", "report.json")
        for path in folder.rglob(name)
    }
    return sorted(candidate for candidate in candidates if is_run(candidate))


def is_run(folder: Path) -> bool:
    """Recognize trainer folders among graph task markers and report output."""
    if any((folder / name).is_file() for name in (METRICS_FILE, "calibration.json")):
        return True
    if "updates" in read_optional(folder / DONE_FILE):
        return True
    return "guesses" in read_optional(folder / "report.json")


def last_update_line(metrics_path: Path) -> dict:
    """Return the last ``{"update": ...}`` record of a metrics.jsonl file."""
    if not metrics_path.is_file():
        return {}
    last_record = {}
    with metrics_path.open(encoding="utf-8") as metrics_file:
        for line in metrics_file:
            with suppress(json.JSONDecodeError):
                record = json.loads(line)
                if "update" in record:
                    last_record = record
    return last_record


def screen_summary(folder: Path) -> Mapping:
    """Return ``compare_vs_ref`` from the nearest screen_summary.json at or above ``folder``."""
    for candidate in (folder, *folder.parents[:2]):
        summary_path = candidate / SCREEN_SUMMARY_FILE
        if summary_path.exists():
            return read_json(summary_path)
    return {}


def run_identity(run_dir: Path, folder: Path, done: dict) -> str:
    """Use the trainer name, falling back to the directory relative to the job."""
    name = done.get("name")
    if name:
        return name
    return run_dir.name if run_dir == folder else run_dir.relative_to(folder).as_posix()


def load_runs(folder: Path, summary_path: Path | None = None) -> list[RunRecord]:
    """Read every run under a run or job folder."""
    summary = read_json(summary_path) if summary_path else screen_summary(folder)
    tallies = summary.get("compare_vs_ref", {})
    records = []
    for run_dir in find_run_folders(folder):
        done = read_optional(run_dir / DONE_FILE)
        name = run_identity(run_dir, folder, done)
        last_metrics = last_update_line(run_dir / METRICS_FILE)
        report = read_optional(run_dir / "report.json")
        calibration = read_optional(run_dir / "calibration.json")
        records.append(
            RunRecord(name, done, last_metrics, tallies.get(name, {}), calibration, report)
        )
    if not is_run(folder):
        completed = {record.name for record in records}
        for name, status in summary.get("status", {}).items():
            if name not in completed:
                records.append(RunRecord(name, {"status": status}, {}, tallies.get(name, {})))
    return sorted(records, key=lambda record: record.name)


def network_and_seed(name: str, metadata: dict | None = None) -> tuple[str, int | None]:
    """Split a run name ``<network>_s<seed>`` into its network and seed."""
    network, marker, seed = name.rpartition("_s")
    if not marker or not seed.isdecimal():
        return (metadata or {}).get("arch", name), (metadata or {}).get("seed")
    return network, int(seed)


def _rounded(value: float | None, digits: int) -> float | None:
    return round(value, digits) if value is not None else None


def tally_cells(tallies: object) -> dict:
    """Return the nine tally cells; empty when the comparison is missing or failed."""
    cells = {}
    for metric in TALLY_METRICS:
        counts = tallies.get(metric, {}) if isinstance(tallies, dict) else {}
        for column_outcome, tally_key in TALLY_OUTCOMES.items():
            cells[f"{metric.split('_')[0]}_{column_outcome}"] = counts.get(tally_key, "")
    return cells


def run_row(record: RunRecord) -> dict:
    """Return one runs.csv row (values rounded as in the design screen table)."""
    network, seed = network_and_seed(record.name, record.done)
    done, last = record.done, record.last_metrics
    best = done.get("best_val_fit") or {}
    report_run = (record.report or {}).get("run", {})
    return dict(
        run=record.name,
        network=network,
        seed=seed,
        status=done.get("status"),
        updates=done.get("updates", last.get("update")),
        weights=done.get("n_params", report_run.get("n_params")),
        elapsed_s=_rounded(done.get("elapsed_s", last.get("elapsed_s")), 1),
        updates_per_s=last.get("updates_per_s", done.get("ups")),
        gpu_mem_mb=last.get("gpu_mem_mb"),
        final_val_fit=_rounded(last.get("val_fit_score", done.get("val_fit_loss")), 4),
        best_val_fit=_rounded(best.get("score"), 4),
        best_at_update=best.get("update"),
        blowup_episodes_dropped=done.get("dropped_blowup_train", ""),
        **tally_cells(record.tallies),
    )


def loss_name(head: str) -> str:
    """Return the training loss of a head from its kind in deep.s2.targets."""
    if head == "grip_lower_bound":
        return "pinball"
    head_spec = targets.HEAD_BY_NAME_WITH_OPTIONAL.get(head)
    is_binary = head_spec is not None and head_spec.kind == "bern"
    return "cross-entropy" if is_binary else "Gaussian NLL"


def head_gain_rows(record: RunRecord, head_groups: Mapping[str, str] | None) -> list[dict]:
    """Return the head_gains.csv rows of one run (final logged gain, nats per tick)."""
    network, seed = network_and_seed(record.name, record.done)
    calibration = {
        **((record.calibration or {}).get("c_k") or {}),
        **(record.done.get("c_k") or {}),
    }
    report = record.report or {}
    calibration = {**(report.get("c_k") or {}), **calibration}
    gains = {**(report.get("head_gain") or {}), **(record.last_metrics.get("head_gain") or {})}
    for head, scores in (report.get("guesses") or {}).items():
        overall = scores.get("slices", {}).get("all", {})
        if overall.get("nll_gain") is not None:
            gains.setdefault(head, overall["nll_gain"])
        if overall.get("calib_c") is not None:
            calibration.setdefault(head, overall["calib_c"])
    head_names = dict.fromkeys((*gains, *(record.done.get("guesses") or ()), *calibration))
    rows = []
    for head in head_names:
        row = dict(network=network, seed=seed, head=head)
        if head_groups is not None:
            row["group"] = head_groups.get(head, head_groups.get("*", ""))
        row["loss"] = loss_name(head)
        row["gain_nats"] = gains.get(head)
        row["calibration_c_k"] = _rounded(calibration.get(head), 4)
        row["run"] = record.name
        rows.append(row)
    return rows


def write_run_tables(
    folder: Path,
    out_dir: Path,
    *,
    head_groups: Mapping[str, str] | None = None,
    summary_path: Path | None = None,
) -> int:
    """Write runs.csv and head_gains.csv for every run under ``folder``; return the run count.

    ``head_groups`` maps a head to a label for the ``group`` column (key ``"*"``
    is the fallback); without it the column is left out.
    """
    records = load_runs(folder, summary_path)
    if not records:
        raise ValueError(f"{folder}: no run folder with {DONE_FILE}")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "runs.csv", [run_row(record) for record in records])
    gain_rows = [row for record in records for row in head_gain_rows(record, head_groups)]
    write_csv(out_dir / "head_gains.csv", gain_rows)
    return len(records)
