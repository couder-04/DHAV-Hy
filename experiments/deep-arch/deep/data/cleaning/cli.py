"""Validate raw folders and their pack from the command line."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from deep.data import pack
from deep.data.analysis.statistics import round_report
from deep.data.cleaning.checks import checks
from deep.data.cleaning.report import report_body
from deep.data.directory_args import add_directory_arguments, collect_directories
from deep.data.pack.format import write_manifest


def main(argv: list[str] | None = None) -> int:
    """Run the raw and packed checks and write the combined report."""
    parser = argparse.ArgumentParser(
        description="Run DRAW and D1 data checks on raw collect folders."
    )
    add_directory_arguments(parser)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--label-fix", type=Path)
    parser.add_argument("--offline-labels", nargs="+", default=[])
    arguments = parser.parse_args(argv)
    directories = collect_directories(parser, arguments)
    if os.path.lexists(arguments.out):
        parser.exit(1, f"output already exists: {arguments.out}\n")
    try:
        raw = report_body(checks(directories, split_json=arguments.split))
        status = raw["verdict"]
        body: dict[str, Any] = dict(DRAW=raw, masks=[])
        summary = dict(
            out=str(arguments.out),
            split_hash=raw["split_rebuild"]["split_hash"],
            episodes={"total": raw["L2.1"]["episodes"]},
            rows_before_cut=raw["L2.4"]["rows_before_cut"],
        )
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".clean-", dir=arguments.out.parent) as temporary_directory:
            if status != "FAIL":
                # D1 uses the same packed view as the graph job.
                pack_directory = Path(temporary_directory) / "pack"
                manifest = pack.PackWriter(
                    directories,
                    arguments.split,
                    pack_directory,
                    label_fix=arguments.label_fix,
                    offline_labels=arguments.offline_labels,
                ).write()
                packed = report_body(checks(pack_directory))
                body.update(D1=packed, masks=packed["masks"])
                summary.update(
                    episodes={
                        name: counts["episodes"] for name, counts in manifest["counts"].items()
                    },
                    rows=manifest["rows"],
                )
                if packed["verdict"] != "pass":
                    status = packed["verdict"]
            body["verdict"] = status
            path = Path(temporary_directory) / "checks.json"
            write_manifest(path, round_report(body))
            os.link(path, arguments.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"clean: {error}\n")
    print(json.dumps(dict(summary, verdict=status, masks=len(body["masks"]))))
    return int(status == "FAIL")
