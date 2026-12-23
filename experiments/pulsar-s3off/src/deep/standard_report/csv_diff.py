"""Compare two CSV tables cell by cell: text cells exactly, numeric cells by a tolerance."""

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_TOLERANCE = 1e-6
COUNT_COLUMNS = {
    "n",
    "updates",
    "weights",
    "best_at_update",
    "blowup_episodes_dropped",
    "seed",
    "finite_labels",
    "val_fit_n",
    "val_fit_finite_labels",
    "defined_draws",
    "seeds_present",
}


@dataclass
class TableDiff:
    """Result of comparing one produced table with its reference.

    Attributes
    ----------
    name : str
        Table file name.
    max_abs_diff : float
        Largest absolute difference over numeric cells (0 when none differ).
    max_scaled_diff : float
        Largest ``|a - b| / max(1, |b|)``; the pass test uses this, so the
        tolerance is absolute near zero and relative for large values.
    problems : list of str
        Structural mismatches (missing columns, row counts, text cells).
    """

    name: str
    max_abs_diff: float = 0.0
    max_scaled_diff: float = 0.0
    problems: list[str] = field(default_factory=list)

    def is_passing(self, tolerance: float = DEFAULT_TOLERANCE) -> bool:
        """Return True when the structure matches and every numeric cell is within tolerance."""
        return not self.problems and self.max_scaled_diff <= tolerance


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV into its header and rows of raw strings."""
    with path.open(encoding="utf-8", newline="") as table_file:
        reader = csv.DictReader(table_file)
        return list(reader.fieldnames or []), list(reader)


def parse_number(text: str) -> float | None:
    """Return the cell as a float, NaN for an empty cell, or None when it is text."""
    if text == "":
        return math.nan
    try:
        return float(text)
    except ValueError:
        return None


def compare_cell(
    diff: TableDiff, location: str, produced: str, reference: str, *, is_exact: bool = False
) -> None:
    """Update ``diff`` with one cell pair."""
    produced_value, reference_value = parse_number(produced), parse_number(reference)
    if produced_value is None or reference_value is None:
        if produced != reference:
            diff.problems.append(f"{location}: {produced!r} != {reference!r}")
        return
    if math.isnan(produced_value) or math.isnan(reference_value):
        if math.isnan(produced_value) != math.isnan(reference_value):
            diff.problems.append(f"{location}: {produced!r} != {reference!r} (missing value)")
        return
    if math.isinf(produced_value) or math.isinf(reference_value):
        if produced_value != reference_value:
            diff.problems.append(f"{location}: {produced!r} != {reference!r}")
        return
    abs_diff = abs(produced_value - reference_value)
    if is_exact and abs_diff:
        diff.problems.append(f"{location}: {produced!r} != {reference!r} (exact count)")
    diff.max_abs_diff = max(diff.max_abs_diff, abs_diff)
    diff.max_scaled_diff = max(diff.max_scaled_diff, abs_diff / max(1.0, abs(reference_value)))


def compare_tables(
    produced_path: Path, reference_path: Path, ignored_columns: tuple[str, ...] = ()
) -> TableDiff:
    """Compare a produced CSV with its reference, row by row in file order.

    Only the reference's columns are compared, so a port may add columns;
    ``ignored_columns`` are skipped (for inputs the reference case lacks).
    """
    diff = TableDiff(reference_path.name)
    produced_header, produced_rows = read_rows(produced_path)
    reference_header, reference_rows = read_rows(reference_path)
    reference_header = [name for name in reference_header if name not in ignored_columns]
    missing = [name for name in reference_header if name not in produced_header]
    if missing:
        diff.problems.append(f"missing columns {missing}")
    if len(produced_rows) != len(reference_rows):
        diff.problems.append(f"row count {len(produced_rows)} != {len(reference_rows)}")
    shared_columns = [name for name in reference_header if name in produced_header]
    count_columns = {
        name
        for name in shared_columns
        if name in COUNT_COLUMNS
        or name.startswith("n_")
        or name.endswith(("_count", "_ticks", "_better", "_tie", "_worse"))
    }
    for row_index, (produced, reference) in enumerate(
        zip(produced_rows, reference_rows, strict=False)
    ):
        for column in shared_columns:
            location = f"row {row_index} {column}"
            compare_cell(
                diff,
                location,
                produced[column] or "",
                reference[column] or "",
                is_exact=column in count_columns,
            )
    return diff
