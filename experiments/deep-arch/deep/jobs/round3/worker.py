"""Train one run, cooperatively checkpoint on SIGTERM, and retain its best predictions."""

import argparse
import logging
import signal
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING

from deep.jobs.round3.checkpoint_outputs import write_best, write_final
from deep.jobs.round3.gate import read_object
from deep.training.checkpoint_io import SLOTS, save_checkpoint
from deep.training.hashing import resume_key
from deep.training.preparation import Prepared, prepare
from deep.training.run_config import train_cfg
from deep.training.run_outputs import done_ok
from deep.training.sources import PackedSource
from deep.training.trainer import RunTrainer

if TYPE_CHECKING:
    import torch

LOG = logging.getLogger(__name__)


class StopRequestedError(RuntimeError):
    """The worker ended at a safe checkpoint boundary after SIGTERM."""


class InterruptibleTrainer(RunTrainer):
    """Pause between updates and save the same state used by ordinary resume."""

    def __init__(self, prepared: Prepared, config: dict, out: Path) -> None:
        self.is_stopping = False
        signal.signal(signal.SIGTERM, self.request_stop)
        super().__init__(prepared, config, out)

    def request_stop(self, _signal_number: int, _frame: FrameType | None) -> None:
        """Defer interruption until the current update and its logging finish."""
        self.is_stopping = True

    def _step(self, batch_table: "torch.Tensor | None") -> None:
        if self.is_stopping:
            slot = SLOTS[self.n_saves % len(SLOTS)]
            save_checkpoint(self.checkpoint_dir, slot, self._snapshot(), self.key)
            raise StopRequestedError(f"saved update {self.update} after SIGTERM")
        super()._step(batch_table)


def _run(arguments: argparse.Namespace) -> None:
    directory = arguments.out
    config = read_object(arguments.config)
    source = PackedSource(arguments.pack, arguments.split, verify_hashes=False)
    prepared = prepare(source, config, arguments.device)
    if not arguments.probe and prepared.guesses != config["guesses"]:
        missing = sorted(set(config["guesses"]) - set(prepared.guesses))
        raise ValueError(f"{directory}: training labels unavailable for {missing}")
    key = resume_key(config, prepared, train_cfg(config))
    done = done_ok(directory, key)
    if done is None:
        trainer = InterruptibleTrainer(prepared, config, directory)
        model, info = trainer.train()
        if trainer.is_stopping:
            raise StopRequestedError("SIGTERM during final evaluation")
        if arguments.probe:
            return
        done = write_final(directory, config, prepared, model, info)
        del trainer, model
    if not arguments.probe and not (directory / "best" / "DONE.json").exists():
        write_best(directory, config, prepared, done)


def main(argv: list[str] | None = None) -> int:
    """Run the selected training task, returning 143 after cooperative SIGTERM."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "pack", "split", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--probe", action="store_true")
    logging.basicConfig(level=logging.INFO)
    try:
        _run(parser.parse_args(argv))
    except StopRequestedError as error:
        LOG.info("%s", error)
        return 143
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
