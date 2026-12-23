"""Write finite CSV cells and JSON summaries for the reference scripts."""

import csv
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, TextIO

import numpy as np


def make_writer(file: TextIO, fields: Sequence[str]) -> csv.DictWriter:
    """Write the column header and return its CSV writer."""
    writer = csv.DictWriter(file, fieldnames=fields)
    writer.writeheader()
    return writer


def csv_row(row: dict[str, Any]) -> dict[str, Any]:
    """Serialize undefined floating cells as empty fields."""
    return {
        key: value if not isinstance(value, (float, np.floating)) or np.isfinite(value) else None
        for key, value in row.items()
    }


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Write a small result table, retaining columns from all head types."""
    records = list(rows)
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        make_writer(file, fields).writerows(csv_row(row) for row in records)


def write_summary(directory: Path, name: str, counts: dict, **details: object) -> None:
    """Write one JSON summary after the CSV results have been written."""
    path = directory / f"{name}_summary.json"
    path.write_text(
        json.dumps({**counts, **details}, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
