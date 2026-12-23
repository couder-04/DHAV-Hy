"""Write the standard report's CSV tables and JSON summaries."""

import csv
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, TextIO

import numpy as np


def make_writer(table_file: TextIO, field_names: Sequence[str]) -> csv.DictWriter:
    """Write the column header and return the CSV writer."""
    writer = csv.DictWriter(table_file, fieldnames=field_names)
    writer.writeheader()
    return writer


def csv_row(row: dict[str, Any]) -> dict[str, Any]:
    """Write undefined floating cells as empty fields."""
    return {
        name: None if isinstance(value, (float, np.floating)) and not np.isfinite(value) else value
        for name, value in row.items()
    }


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write a table whose columns are the union of every row's keys, in first-seen order."""
    records = list(rows)
    field_names = list(dict.fromkeys(name for row in records for name in row))
    with path.open("w", newline="", encoding="utf-8") as table_file:
        make_writer(table_file, field_names).writerows(csv_row(row) for row in records)


def write_summary(directory: Path, name: str, counts: dict, **details: object) -> None:
    """Write `<name>_summary.json` next to the tables it describes."""
    path = directory / f"{name}_summary.json"
    text = json.dumps({**counts, **details}, indent=2, allow_nan=False, default=_json_value)
    path.write_text(text + "\n", encoding="utf-8")


def read_json(path: Path) -> dict | list:
    """Read one JSON file whose top level is an object or a list."""
    with path.open(encoding="utf-8") as json_file:
        return json.load(json_file)


def _json_value(value: object) -> object:
    """Convert NumPy scalars, which the JSON encoder does not know."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")
