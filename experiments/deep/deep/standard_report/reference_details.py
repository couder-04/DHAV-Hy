"""Compare checkpoint-scoring diagnostics and episode sums with the design outputs."""

from pathlib import Path

import numpy as np

from deep.standard_report.csv_diff import TableDiff, compare_cell
from deep.standard_report.tables_io import read_json


def compare_archive(produced: Path, reference: Path) -> TableDiff:
    """Compare archive layout, exact counts, and float64 episode statistics."""
    diff = TableDiff(reference.name)
    if not produced.is_file():
        diff.problems.append("not produced")
        return diff
    with (
        np.load(produced, allow_pickle=False) as actual,
        np.load(reference, allow_pickle=False) as expected,
    ):
        if set(actual.files) != set(expected.files):
            diff.problems.append("archive fields differ")
        for field in set(actual.files) & set(expected.files):
            observed, stored = actual[field], expected[field]
            if observed.shape != stored.shape:
                diff.problems.append(f"{field}: shapes differ")
            elif stored.dtype.kind != "f":
                if not np.array_equal(observed, stored):
                    diff.problems.append(f"{field}: exact values differ")
            else:
                _compare_numbers(diff, field, observed, stored)
                if field == "sums":
                    count_columns = np.flatnonzero(expected["sum_fields"] == "covered_count")
                    if not np.array_equal(observed[..., count_columns], stored[..., count_columns]):
                        diff.problems.append("covered counts differ")
    return diff


def _compare_numbers(diff: TableDiff, field: str, observed: np.ndarray, stored: np.ndarray) -> None:
    finite = np.isfinite(stored)
    if not np.array_equal(observed[~finite], stored[~finite], equal_nan=True):
        diff.problems.append(f"{field}: nonfinite values differ")
    actual, expected = observed[finite], stored[finite]
    if not np.isfinite(actual).all():
        diff.problems.append(f"{field}: expected finite values")
        return
    difference = np.abs(actual - expected)
    diff.max_abs_diff = max(diff.max_abs_diff, float(difference.max(initial=0)))
    scaled = difference / np.maximum(1, np.abs(expected))
    diff.max_scaled_diff = max(diff.max_scaled_diff, float(scaled.max(initial=0)))


def compare_diagnostics(produced: Path, reference: Path) -> TableDiff:
    """Compare calibration and fit-subset totals, with exact episode and tick counts."""
    diff = TableDiff(reference.name)
    actual, expected = read_json(produced), read_json(reference)
    for field in ("counts", "fit_keys", "split_hash", "folders"):
        if actual.get(field) != expected.get(field):
            diff.problems.append(f"{field}: exact values differ")
    if "calibration" in expected:
        pending = [("calibration", actual.get("calibration"), expected["calibration"])]
        while pending:
            name, observed, stored = pending.pop()
            if isinstance(stored, dict):
                if not isinstance(observed, dict) or observed.keys() != stored.keys():
                    diff.problems.append(f"{name}: fields differ")
                    continue
                pending.extend(
                    (f"{name}.{key}", observed[key], value) for key, value in stored.items()
                )
            else:
                compare_cell(
                    diff, name, str(observed), str(stored), is_exact=name.endswith(".rows")
                )
    if "fit_totals" in expected:
        observed, stored = np.asarray(actual.get("fit_totals")), np.asarray(expected["fit_totals"])
        if observed.shape != stored.shape or not np.array_equal(observed[-1], stored[-1]):
            diff.problems.append("fit_totals: layout or counts differ")
        else:
            _compare_numbers(diff, "fit_totals", observed, stored)
    return diff
