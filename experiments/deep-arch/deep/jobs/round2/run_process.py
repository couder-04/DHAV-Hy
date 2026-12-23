"""One training run in its own process (own RNG, own CUDA context): the job's unit of work.

usage: python -m deep.jobs.round2.run_process --config run.json --pack DIR --split split.json
           --out RUN_DIR --device cuda:0
A run with a valid DONE.json is skipped; otherwise the trainer resumes from its checkpoints.
"""

import argparse
import json
import sys
from pathlib import Path


def is_finished(run_dir: Path) -> bool:
    """Return True when the run wrote DONE.json with status done."""
    done_path = run_dir / "DONE.json"
    if not done_path.exists():
        return False
    with open(done_path) as file:
        return json.load(file).get("status") == "done"


def main(argv: list[str] | None = None) -> int:
    """Train one config; return 0 when its DONE.json is written."""
    parser = argparse.ArgumentParser()
    for name in ("--config", "--pack", "--split", "--out", "--device"):
        parser.add_argument(name, required=True)
    arguments = parser.parse_args(argv)
    run_dir = Path(arguments.out)
    if is_finished(run_dir):
        print(f"skip {run_dir.name}: DONE", flush=True)
        return 0
    from deep.training import sources, trainer  # noqa: PLC0415 - torch loads in the child only

    with open(arguments.config) as file:
        config = json.load(file)
    source = sources.PackedSource(arguments.pack, arguments.split, verify_hashes=False)
    trainer.train_run(config, source, run_dir, arguments.device)
    return 0 if is_finished(run_dir) else 1


if __name__ == "__main__":
    sys.exit(main())
