"""Run the one-node S2 round 3 training job."""

import fcntl
import logging
import os
import signal
from types import FrameType

from deep.jobs.round3.job import Round3Job
from deep.jobs.round3.settings import parse, settings_from


def main(argv: list[str] | None = None) -> int:
    """Run the selected submission and forward SIGTERM to active workers."""
    logging.basicConfig(level=logging.INFO)
    job = Round3Job(settings_from(parse(argv)))

    def request_stop(_signal_number: int, _frame: FrameType | None) -> None:
        job.stop.set()

    previous = signal.signal(signal.SIGTERM, request_stop)
    try:
        # ROUND3_LOCK_NAME: a replacement scheduler started inside the same allocation while the
        # first is stopped (SIGSTOP keeps its batch script and so the node alive) uses its own lock.
        lock_name = os.environ.get("ROUND3_LOCK_NAME", "job.lock")
        with (job.out / lock_name).open("a", encoding="utf-8") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"{job.out}: another round 3 submission is active") from error
            return job.run()
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
