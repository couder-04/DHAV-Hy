"""Command line of the experiment registry: list the entries, filtered by stage or source."""

import argparse
import json
from collections.abc import Sequence

from deep.experiments import registry, round2
from deep.experiments.experiment import SOURCES


def main(argv: Sequence[str] | None = None) -> int:
    """Print one line per experiment and a count of entries that are not wired."""
    parser = argparse.ArgumentParser(prog="python -m deep.experiments", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    list_parser = commands.add_parser("list", help="one line per experiment")
    list_parser.add_argument("--stage", default=None, help="only this stage, e.g. s2")
    list_parser.add_argument("--source", default=None, choices=SOURCES)
    round2_parser = commands.add_parser("round2", help="print the stitched round 2 run configs")
    round2_parser.add_argument("--list", action="store_true", required=True)
    arguments = parser.parse_args(argv)

    if arguments.command == "round2":
        for config in round2.run_configs():
            print(json.dumps(config, sort_keys=True))
        return 0

    entries = list(registry.REGISTRY)
    if arguments.stage:
        entries = [entry for entry in entries if entry.stage == arguments.stage]
    if arguments.source:
        entries = [entry for entry in entries if entry.source == arguments.source]
    for entry in entries:
        print(entry.summary_line())
    not_wired_count = sum(not entry.is_wired for entry in entries)
    print(f"{len(entries)} experiments, {not_wired_count} not wired")
    return 0
