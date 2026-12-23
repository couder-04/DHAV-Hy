"""Write one battery JSON + CSVs per policy, and the cross-policy comparison CSV."""

import csv
import json
import re
from pathlib import Path

import numpy as np

from deep.s4.battery.organiser_table import organiser_detail_rows

TRACE_DUMP_KEY = "_trace"
SAFE_NAME_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")


def _cell(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, list | tuple):
        return ";".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return value


def _safe_filename(name: str) -> str:
    return SAFE_NAME_PATTERN.sub("_", name).strip("_") or "scenario"


def _wheel_cap_summary_rows(wheel_cap: dict) -> list[dict]:
    by_cap = wheel_cap.get("by_cap", {})
    loss_vs_45 = wheel_cap.get("loss_vs_45", {})
    rows = []
    for cap_label, metrics in by_cap.items():
        row = {"cap_rad_s": float(cap_label)} | metrics
        if cap_label in loss_vs_45:
            row |= loss_vs_45[cap_label]
        rows.append(row)
    return rows


def _write_trace_dumps(runs: list[dict], out_folder: Path) -> None:
    trace_records = [record for record in runs if record.get(TRACE_DUMP_KEY)]
    if not trace_records:
        return
    trace_dir = out_folder / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    for record in trace_records:
        scenario_slug = _safe_filename(str(record["scenario"]))
        seed_tag = record.get("seed_index", record.get("seed", 0))
        trace_path = trace_dir / f"{scenario_slug}_seed{seed_tag}.npz"
        arrays = {key: np.asarray(value) for key, value in record[TRACE_DUMP_KEY].items()}
        np.savez_compressed(trace_path, **arrays)


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows with the union of their keys (first-seen order) as columns."""
    columns: list[str] = []
    for row in rows:
        columns += [key for key in row if key not in columns]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows({key: _cell(value) for key, value in row.items()} for row in rows)


def write_policy_result(result: dict, out_folder: Path) -> Path:
    """Write ``battery.json``, ``runs.csv`` and optional summary/trace files into a new folder.

    Returns the JSON path. The folder must not exist (never overwrite a result).
    """
    out_folder.mkdir(parents=True, exist_ok=False)
    has_traces = any(TRACE_DUMP_KEY in record for record in result["runs"])
    if has_traces:
        # Persist compact NPZ traces separately so battery.json stays pure JSON.
        _write_trace_dumps(result["runs"], out_folder)
        json_payload = result | {
            "runs": [
                {key: value for key, value in record.items() if key != TRACE_DUMP_KEY}
                for record in result["runs"]
            ]
        }
    else:
        json_payload = result
    json_path = out_folder / "battery.json"
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(json_payload, stream, indent=1, sort_keys=True)
        stream.write("\n")
    runs = [
        {key: value for key, value in record.items() if key not in ("per_minute", TRACE_DUMP_KEY)}
        for record in result["runs"]
    ]
    write_csv(out_folder / "runs.csv", runs)
    minutes = [
        {"scenario": record["scenario"], "seed": record["seed"]} | minute
        for record in result["runs"]
        for minute in record.get("per_minute", [])
    ]
    if minutes:
        write_csv(out_folder / "long_run_minutes.csv", minutes)
    organiser_rows = organiser_detail_rows(
        result["runs"], count_harness_falls=result.get("count_harness_falls", False)
    )
    if organiser_rows:
        write_csv(out_folder / "organiser_2026_11_30.csv", organiser_rows)
    wheel_cap = result.get("wheel_cap")
    if wheel_cap and wheel_cap.get("by_cap"):
        write_csv(out_folder / "wheel_cap_summary.csv", _wheel_cap_summary_rows(wheel_cap))
    return json_path


def read_policy_result(path: Path) -> dict:
    """Read one ``battery.json``."""
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)
