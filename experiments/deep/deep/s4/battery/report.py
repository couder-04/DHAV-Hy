"""Write one battery JSON + CSVs per policy, and the cross-policy comparison CSV."""

import csv
import json
from pathlib import Path

from deep.s4.battery.organiser_table import organiser_detail_rows


def _cell(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, list | tuple):
        return ";".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return value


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
    """Write ``battery.json``, ``runs.csv`` and ``organiser_2026_11_30.csv`` into a new folder.

    Returns the JSON path. The folder must not exist (never overwrite a result).
    """
    out_folder.mkdir(parents=True, exist_ok=False)
    json_path = out_folder / "battery.json"
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=1, sort_keys=True)
        stream.write("\n")
    runs = [
        {key: value for key, value in record.items() if key != "per_minute"}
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
    organiser_rows = organiser_detail_rows(result["runs"])
    if organiser_rows:
        write_csv(out_folder / "organiser_2026_11_30.csv", organiser_rows)
    return json_path


def read_policy_result(path: Path) -> dict:
    """Read one ``battery.json``."""
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)
