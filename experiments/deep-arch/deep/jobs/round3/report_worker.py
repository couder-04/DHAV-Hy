"""Publish one best-checkpoint report directory after the standard report succeeds."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from deep.jobs.round3.gate import read_object
from deep.standard_report.__main__ import main as standard_report


def main(argv: list[str] | None = None) -> int:
    """Validate the report input and publish the complete report atomically."""
    command = list(sys.argv[1:] if argv is None else argv)
    run_dir = Path(command[0])
    if read_object(run_dir / "DONE.json").get("checkpoint_kind") != "best":
        raise ValueError(f"{run_dir}: expected best-checkpoint predictions")
    out_index = command.index("--out") + 1
    output = Path(command[out_index])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".report-", dir=output.parent) as staging:
        command[out_index] = staging
        code = standard_report(command)
        if code == 0:
            Path(staging).rename(output)
        return code


if __name__ == "__main__":
    raise SystemExit(main())
