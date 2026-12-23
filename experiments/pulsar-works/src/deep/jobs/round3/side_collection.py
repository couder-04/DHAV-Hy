"""Run the S2 collector in batches on spare cores until a deadline (round 4, inside the GPU job).

Reuses the round 2 CollectionRunner: batch folders with their own seeds, a pause while node RAM
is above the ceiling, nice for every batch. The caller pins this process (and so its children)
to its cores with taskset. Everything after "--" goes to `python -m deep.data.collection.cli`.

    python -m deep.jobs.round3.side_collection --out DIR --workers 10 --deadline-s END
        [--target-episodes N] -- --scripts S --drivers a,b --duration 12 ...
"""

import argparse
import signal
import sys
import time
from pathlib import Path
from types import FrameType

from deep.jobs.round2.collection import CollectionRunner
from deep.jobs.round2.node_monitor import NodeMonitor
from deep.jobs.round2.settings import RAM_CEILING_SHARE, CollectionSettings

POLL_S = 10.0


def parse(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Split our options from the collector's (after "--")."""
    split_at = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--deadline-s", type=float, required=True, help="epoch seconds")
    parser.add_argument("--target-episodes", type=int, default=0, help="0 = until the deadline")
    parser.add_argument("--episodes-per-batch", type=int, default=399)
    parser.add_argument("--first-seed", type=int, default=400_000)
    parser.add_argument("--niceness", type=int, default=19)
    parser.add_argument("--ram-ceiling", type=float, default=RAM_CEILING_SHARE)
    parser.add_argument("--batch-prefix", default="s2_round4_batch")
    parser.add_argument(
        "--collector-script", type=Path, help="a script run instead of the collector (CPU tests)"
    )
    arguments = parser.parse_args(argv[:split_at])
    collector_arguments = argv[split_at + 1 :]
    if not collector_arguments:
        parser.error("collector arguments after -- are required")
    if any(name in collector_arguments for name in ("--out", "--episodes", "--workers", "--seed")):
        parser.error("--out, --episodes, --workers and --seed are set per batch")
    return arguments, collector_arguments


def settings_from(arguments: argparse.Namespace, collector: list[str]) -> CollectionSettings:
    """Return the runner settings with the collector command as the batch prefix."""
    collector_entry = (
        ("-m", "deep.data.collect")  # the runnable entry: collection/cli.py has no __main__ guard
        if arguments.collector_script is None
        else (str(arguments.collector_script),)
    )
    return CollectionSettings(
        command_prefix=(sys.executable, *collector_entry, *collector),
        out_dir=arguments.out.resolve(),
        episodes_per_batch=arguments.episodes_per_batch,
        target_episodes=arguments.target_episodes,
        first_seed=arguments.first_seed,
        niceness=arguments.niceness,
        ram_ceiling_share=arguments.ram_ceiling,
        batch_prefix=arguments.batch_prefix,
    )


def main(argv: list[str] | None = None) -> int:
    """Collect until the deadline, the target count, or SIGTERM; end the running batch."""
    arguments, collector = parse(sys.argv[1:] if argv is None else argv)
    settings = settings_from(arguments, collector)
    monitor = NodeMonitor(settings.out_dir / "telemetry", period_s=30.0)
    runner = CollectionRunner(settings, monitor, lambda: arguments.workers)
    is_stopped = False

    def request_stop(_signal_number: int, _frame: FrameType | None) -> None:
        nonlocal is_stopped
        is_stopped = True

    signal.signal(signal.SIGTERM, request_stop)
    monitor.start()
    runner.start()
    try:
        while not is_stopped and runner.is_alive() and time.time() < arguments.deadline_s:
            time.sleep(min(POLL_S, max(0.0, arguments.deadline_s - time.time())))
    finally:
        runner.stop()
        monitor.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
