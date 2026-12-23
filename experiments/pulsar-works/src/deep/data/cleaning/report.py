"""Summarize check outcomes and persist cleaning artifacts."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from deep.data import split
from deep.data.analysis.statistics import round_report
from deep.data.cleaning.rules import PREFIX, check_status
from deep.data.pack.format import write_manifest

USABLE_MIN = 0.95  # N2: usable share per driver x delay-quartile cell, else reported apart


def accounting(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Count N2 outcomes by folder and by driver and command-delay quartile."""
    outcomes = {}
    for record in records:
        outcomes[record["outcome"]] = outcomes.get(record["outcome"], 0) + 1
    delay_ms = np.array([record["cmd_delay"] for record in records], np.float64)
    is_finite = np.isfinite(delay_ms)
    edges_ms = (
        np.quantile(delay_ms[is_finite], [0.25, 0.5, 0.75]) if is_finite.any() else np.zeros(3)
    )
    quartiles = np.where(
        is_finite, np.searchsorted(edges_ms, np.nan_to_num(delay_ms), side="right"), -1
    )
    cells: dict[str, dict[str, Any]] = {}
    for record, quartile in zip(records, quartiles, strict=False):
        cell = cells.setdefault(
            f"{record['driver']}|q{int(quartile) + 1 if quartile >= 0 else '?'}",
            dict(n=0, usable=0),
        )
        cell["n"] += 1
        cell["usable"] += record["outcome"] == "usable"
    for cell in cells.values():
        cell["share"] = cell["usable"] / cell["n"]
    apart = sorted(key for key, cell in cells.items() if cell["share"] < USABLE_MIN)
    per_folder = {}
    for record in records:
        folder_counts = per_folder.setdefault(record["folder"], dict(requested=0))
        folder_counts["requested"] += 1
        folder_counts[record["outcome"]] = folder_counts.get(record["outcome"], 0) + 1
    errors = {}
    for record in records:
        if record["error"]:
            key = str(record["error"]).split(":")[0][:60]
            errors[key] = errors.get(key, 0) + 1
    return dict(
        status=check_status(True, bool(apart)),
        requested=len(records),
        outcomes=outcomes,
        delay_quartile_edges=edges_ms.tolist(),
        cells=cells,
        reported_apart=apart,
        per_folder=per_folder,
        drop_reasons=errors,
    )


def prefix_copies(
    fingerprints: Mapping[str, list[str]],
    partition: dict[str, Any] | None = None,
    short_episodes: int = 0,
) -> dict[str, Any]:
    """Find identical prefixes and flag groups spanning multiple sets for N3.

    Represent test keys by their hash prefixes.
    """
    groups = []
    for fingerprint, keys in fingerprints.items():
        if len(keys) < 2:
            continue
        memberships = [split.set_of(partition, key) if partition else None for key in keys]
        shown = [
            f"test:{split.key_hash(key)[:12]}" if set_name == "test" else key
            for key, set_name in zip(keys, memberships, strict=False)
        ]
        groups.append(
            dict(
                keys=sorted(shown),
                sets=sorted(
                    {set_name for set_name in memberships if set_name and set_name != "excluded"}
                ),
                fingerprint=fingerprint[:16],
            )
        )
    cross = [group for group in groups if len(group["sets"]) > 1]
    return dict(
        status=check_status(not cross, bool(groups)),
        groups=groups[:40],
        n_groups=len(groups),
        cross_split=len(cross),
        short_episodes=int(short_episodes),
        prefix_ticks=PREFIX,
        checked_sets=partition is not None,
    )


def verdict(report: Mapping[str, Any]) -> str:
    """FAIL if any check FAILs, else warn if any warns, else pass."""
    statuses = [
        value["status"]
        for key, value in report.items()
        if isinstance(value, dict) and "status" in value
    ]
    return "FAIL" if "FAIL" in statuses else ("warn" if "warn" in statuses else "pass")


def report_body(report: Mapping[str, Any]) -> dict[str, Any]:
    """Return the JSON report contents and overall verdict."""
    return {
        **{key: value for key, value in report.items() if key != "_filters"},
        "verdict": verdict(report),
    }


def write(report: Mapping[str, Any], out_dir: str | Path) -> Path:
    """Write the rounded checks, head masks and optional row and episode filters."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filter_values = report.get("_filters")
    write_manifest(out_dir / "checks.json", round_report(report_body(report)))
    write_manifest(out_dir / "masks.json", report.get("masks", []))
    if filter_values is not None:
        np.savez_compressed(
            out_dir / "filters.npz",
            **{key: value for key, value in filter_values.items() if key != "counts"},
        )
    return out_dir
