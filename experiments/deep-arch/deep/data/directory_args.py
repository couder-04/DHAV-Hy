"""Parse a collect directory list shared by data command-line tools."""

from argparse import ArgumentParser, Namespace
from pathlib import Path


def add_directory_arguments(parser: ArgumentParser) -> None:
    """Require either comma-separated directories or a newline-delimited file."""
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dirs", help="comma-separated collect folders")
    group.add_argument("--dirs-file", type=Path, help="file with one collect folder per line")


def collect_directories(parser: ArgumentParser, arguments: Namespace) -> list[str]:
    """Read the requested directory list, ignoring blank entries."""
    if arguments.dirs_file is None:
        entries = arguments.dirs.split(",")
    else:
        try:
            entries = arguments.dirs_file.read_text(encoding="utf-8").splitlines()
        except OSError as error:
            parser.error(str(error))
    directories = [entry.strip() for entry in entries if entry.strip()]
    if not directories:
        parser.error("--dirs or --dirs-file needs at least one collect folder")
    return directories
