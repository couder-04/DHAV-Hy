"""Write episodes.csv, cells.csv and README.md for one S3 run folder.

Usage: ``python -m deep.s3.summary <run folder> <out folder> [--workers 32]``.
Reads ``<run>/episodes/<policy>/<cell>/<seed>.json`` (never the .npz traces)
and ``<run>/lines/P*/*.json``; writes only into the new out folder.
"""

import csv
import json
import subprocess
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic, strftime

from deep.s3.summary.cells import cell_records, check_lines
from deep.s3.summary.episode_rows import LEAD_COLUMNS, episode_row


def _read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _episode_paths(run_folder: Path) -> list[Path]:
    return sorted(
        path
        for path in (run_folder / "episodes").glob("*/*/*.json")
        if not path.name.endswith(".receipt.json")
    )


def _cell_priorities(lines: list[dict]) -> dict[tuple[str, str], int]:
    priorities: dict[tuple[str, str], int] = {}
    for line in lines:
        for cell_id in line.get("cell_ids", []):
            key = (line["policy"], cell_id)
            priorities[key] = min(priorities.get(key, 99), int(line["priority"]))
    return priorities


class _Worker:
    """Per-process cell priorities, set once so tasks carry only a path."""

    priorities: dict[tuple[str, str], int] = {}


def _init_worker(priorities: dict[tuple[str, str], int]) -> None:
    _Worker.priorities = priorities


def _flatten(path: Path) -> dict | str:
    priorities = _Worker.priorities
    try:
        row = _read_json(path)
    except (OSError, ValueError) as error:
        return f"{path}: {type(error).__name__}: {error}"
    return episode_row(row, priorities.get((row.get("policy"), row.get("cell_id"))))


def _write_csv(path: Path, rows: list[dict], lead: tuple[str, ...]) -> None:
    names = set().union(*(row.keys() for row in rows)) if rows else set()
    columns = [name for name in lead if name in names] + sorted(names - set(lead))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(
            {key: ("" if value is None else value) for key, value in row.items()} for row in rows
        )


def _code_revision() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def summarize(run_folder: Path, out_folder: Path, workers: int = 1) -> dict:
    """Build the three outputs and return the README facts."""
    started_s = monotonic()
    out_folder.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier summary
    lines = [_read_json(path) for path in sorted((run_folder / "lines").glob("P*/*.json"))]
    priorities = _cell_priorities(lines)
    paths = _episode_paths(run_folder)
    _init_worker(priorities)
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(priorities,)) as pool:
            results = list(pool.map(_flatten, paths, chunksize=256))
    else:
        results = [_flatten(path) for path in paths]
    rows = [result for result in results if isinstance(result, dict)]
    errors = [result for result in results if isinstance(result, str)]
    _write_csv(out_folder / "episodes.csv", rows, LEAD_COLUMNS)
    cells = cell_records(rows)
    _write_csv(out_folder / "cells.csv", cells, ("policy", "test", "cell_id", "priority"))
    plan_path = run_folder / "plan.json"
    edge = _read_json(plan_path)["edge"] if plan_path.exists() else {}
    seed_counts = {
        "coarse": edge.get("coarse_seeds", 3),
        "confirmation": edge.get("confirmation_seeds", 30),
    }
    facts = {
        "run_folder": str(run_folder),
        "code_revision": _code_revision(),
        "written": strftime("%Y-%m-%d %H:%M:%S %Z"),
        "episode_jsons": len(paths),
        "episode_rows": len(rows),
        "cell_rows": len(cells),
        "unreadable_jsons": errors,
        "line_check": check_lines(lines, rows, seed_counts),
        "wall_s": round(monotonic() - started_s, 1),
    }
    _write_readme(out_folder / "README.md", facts)
    return facts


def _write_readme(path: Path, facts: dict) -> None:
    text = "\n".join(
        [
            "# S3 episode summary",
            "",
            f"- run folder: `{facts['run_folder']}`",
            f"- code revision: `{facts['code_revision']}`; written {facts['written']}",
            f"- episode JSONs: {facts['episode_jsons']}; episodes.csv rows: "
            f"{facts['episode_rows']}; cells.csv rows: {facts['cell_rows']}",
            f"- unreadable JSONs: {len(facts['unreadable_jsons'])}",
            f"- line re-check (coarse + confirmation decisions): {facts['line_check']}",
            f"- wall time: {facts['wall_s']} s",
            "- smoothness columns are empty with `smoothness_source = missing` when the run did",
            "  not record them (v6); `<phase>.gate.*` still holds the overall joint-acceleration",
            "  and action-rate RMS.",
            "",
            *(f"  - {error}" for error in facts["unreadable_jsons"][:50]),
        ]
    )
    path.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    """Parse the command line and write the summary."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run_folder", type=Path)
    parser.add_argument("out_folder", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    facts = summarize(args.run_folder, args.out_folder, args.workers)
    print(json.dumps({key: value for key, value in facts.items() if key != "unreadable_jsons"}))


if __name__ == "__main__":
    main()
