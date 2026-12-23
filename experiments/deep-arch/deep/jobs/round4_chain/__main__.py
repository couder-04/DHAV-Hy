"""Run the round 4 node chain: python -m deep.jobs.round4_chain --out DIR ... (see chain.py)."""

import signal
from types import FrameType

from deep.jobs.round4_chain.chain import ChainJob
from deep.jobs.round4_chain.settings import parse


def main(argv: list[str] | None = None) -> int:
    """Run the chain and forward SIGTERM to every child."""
    job = ChainJob(parse(argv))

    def request_stop(_signal_number: int, _frame: FrameType | None) -> None:
        job.stop()

    previous = signal.signal(signal.SIGTERM, request_stop)
    try:
        return job.run()
    finally:
        job.stop()
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    raise SystemExit(main())
