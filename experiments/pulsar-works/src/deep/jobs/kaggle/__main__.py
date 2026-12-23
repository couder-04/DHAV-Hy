"""Private Kaggle relay command line (dry run unless ``--execute``).

``python -m deep.jobs.kaggle push <folder> owner/slug [--version-message M] [--execute]``
``python -m deep.jobs.kaggle pull owner/slug <destination> [--execute]``
``python -m deep.jobs.kaggle verify <folder>`` (local SHA-256 check only)
"""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import mkdtemp

from deep.jobs.kaggle.manifest import verify_manifest
from deep.jobs.kaggle.relay import DatasetRef, KaggleRelay, print_runner, subprocess_runner


def main() -> None:
    """Parse the command line and run one relay step."""
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    push = commands.add_parser("push")
    push.add_argument("folder", type=Path)
    push.add_argument("dataset", type=DatasetRef.parse)
    push.add_argument("--version-message")
    pull = commands.add_parser("pull")
    pull.add_argument("dataset", type=DatasetRef.parse)
    pull.add_argument("destination", type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("folder", type=Path)
    for sub_parser in (push, pull):
        sub_parser.add_argument("--execute", action="store_true", help="run, not just print")
    args = parser.parse_args()
    if args.command == "verify":
        print(f"{len(verify_manifest(args.folder))} files match the manifest")
        return
    runner = subprocess_runner if args.execute else print_runner
    relay = KaggleRelay(runner, Path(mkdtemp(prefix="kaggle_relay_")), is_executed=args.execute)
    if args.command == "push":
        relay.push(args.folder, args.dataset, version_message=args.version_message)
    else:
        relay.pull(args.dataset, args.destination)


if __name__ == "__main__":
    main()
