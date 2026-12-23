"""Build and verify the D53 resistance relabel and push exclusion manifest."""

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from deep.data.cleaning.mass_fix_scan import (
    AIR_DENSITY_KG_M3,
    DROP_REASON,
    MASS_TOLERANCE_KG,
    RESISTANCE_FORMULA,
    ROBOT_MASS_KG,
    recompute_resistance,
    right_mass_kg,
    scan_folders,
    summarize,
)
from deep.data.directory_args import add_directory_arguments, collect_directories
from deep.data.split.keys import sha

__all__ = [
    "AIR_DENSITY_KG_M3",
    "DROP_REASON",
    "MASS_FIX_VERSION",
    "MASS_TOLERANCE_KG",
    "ROBOT_MASS_KG",
    "build_mass_fix",
    "load_mass_fix",
    "recompute_resistance",
    "right_mass_kg",
    "write_mass_fix",
]

MASS_FIX_VERSION = 2  # 2: robot mass x link_mass (29 Nov)


def _content_hash(fix: dict[str, Any]) -> str:
    content = {name: value for name, value in fix.items() if name != "sha256"}
    return sha(json.dumps(content, sort_keys=True, separators=(",", ":"), allow_nan=False))


def build_mass_fix(directories: Sequence[str | Path], workers: int) -> dict[str, Any]:
    """Scan collect folders and return the hashed relabel and drop manifest."""
    folders, records = scan_folders(directories, workers)
    wrong = [record for record in records if record.is_wrong_mass]
    fix = dict(
        version=MASS_FIX_VERSION,
        rule="D53 A+C",
        robot_mass_kg=ROBOT_MASS_KG,
        tolerance_kg=MASS_TOLERANCE_KG,
        resistance_formula=RESISTANCE_FORMULA,
        folders=folders,
        relabel=[record.key for record in wrong],
        drop={record.key: DROP_REASON for record in wrong if record.is_pushed},
        stats=summarize(records),
    )
    fix["sha256"] = _content_hash(fix)
    return fix


def write_mass_fix(path: str | Path, fix: dict[str, Any]) -> None:
    """Atomically write the mass fix manifest as UTF-8 JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mass-fix-", dir=output_path.parent) as temporary_directory:
        temporary_path = Path(temporary_directory) / output_path.name
        with temporary_path.open("w", encoding="utf-8") as output_file:
            json.dump(fix, output_file, indent=1, sort_keys=True, allow_nan=False)
        os.replace(temporary_path, output_path)


def load_mass_fix(path: str | Path) -> dict[str, Any]:
    """Load the manifest and raise ValueError if the content hash differs."""
    with Path(path).open(encoding="utf-8") as fix_file:
        fix = json.load(fix_file)
    if not isinstance(fix, dict) or fix.get("sha256") != _content_hash(fix):
        raise ValueError(f"{path}: mass fix sha256 does not match the content")
    return fix


def main(argv: list[str] | None = None) -> int:
    """Build a mass fix once and print a JSON summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_directory_arguments(parser)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", default=16, type=int)
    arguments = parser.parse_args(argv)
    directories = collect_directories(parser, arguments)
    if os.path.lexists(arguments.out):
        parser.exit(1, f"output already exists: {arguments.out}\n")
    try:
        fix = build_mass_fix(directories, arguments.workers)
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".mass-fix-", dir=arguments.out.parent) as directory:
            temporary_path = Path(directory) / arguments.out.name
            write_mass_fix(temporary_path, fix)
            os.link(temporary_path, arguments.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"mass_fix: {error}\n")
    print(
        json.dumps(
            dict(
                out=str(arguments.out),
                folders=len(fix["folders"]),
                relabel=len(fix["relabel"]),
                drop=len(fix["drop"]),
                stats=fix["stats"],
                sha256=fix["sha256"],
            )
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
