"""Flatten and save importance results with the original table schema."""

import csv
import json
from pathlib import Path
from typing import Any


def to_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten the importance result to one row per group and guess."""
    rows = []
    for group, scores in result["groups"].items():
        for guess, kind in zip(result["guesses"], result["kinds"], strict=False):
            rows.append(
                dict(
                    group=group,
                    guess=guess,
                    kind=kind,
                    ridge_nats=scores["ridge"][guess],
                    mi_nats=scores["mi"][guess],
                    rows=result["rows"][guess],
                    episodes=result["episodes"],
                    cols=scores["cols"],
                    over=(
                        "base " + result["base"]
                        if result["base"] and group != result["base"]
                        else "prior"
                    ),
                )
            )
    return rows


def save_importance(result: dict[str, Any], path: str | Path) -> tuple[Path, Path]:
    """Write importance JSON and CSV with the same filename stem."""
    stem = Path(path)
    stem.parent.mkdir(parents=True, exist_ok=True)
    with stem.with_suffix(".json").open("w", encoding="utf-8") as json_file:
        json.dump(result, json_file, indent=1)
    rows = to_rows(result)
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return stem.with_suffix(".json"), stem.with_suffix(".csv")
