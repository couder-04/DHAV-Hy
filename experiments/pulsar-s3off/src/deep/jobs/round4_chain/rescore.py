"""Re-score the round-3 runs (read-only) into a new folder: C1, Q2 and the C5 tables.

    python -m deep.jobs.round4_chain.rescore --runs DIR [DIR ...] --pack P --split S --out O
        [--prior priors.csv] [--device cuda]

Per run: the standard report's step 4 with the corrected C1 spike scoring, the fit-subset
gain against the independent prior (Q14, the trainer-prior gain kept, labelled) and the
sigma-floor diagnostic (Q2). N3 also emits W2 resets and command-delay label distributions
alongside the time-slice scores (C5). A run whose output folder holds DONE.json is skipped.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_commands(run_dir: Path, arguments: argparse.Namespace) -> list[list[str]]:
    """Return the best-checkpoint scoring command of a round-3 run."""
    out = arguments.out / run_dir.name
    report = [sys.executable, "-m", "deep.standard_report", str(run_dir)]
    report += ["--out", str(out / "report"), "--data", str(arguments.pack)]
    report += ["--split", str(arguments.split), "--steps", "runs", "step4"]
    report += ["--device", arguments.device, "--fit-prior", "independent"]
    report += ["--sigma-floor-diagnostic", "--best-checkpoint", arguments.checkpoint]
    if run_dir.name.startswith("N3_"):
        report += ["--delay-diagnostic"]
    if arguments.prior is not None:
        report += ["--prior", str(arguments.prior)]
    return [report]


def parse(argv: list[str] | None) -> argparse.Namespace:
    """Parse the re-scoring options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="*", default=[])
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--checkpoint", default="checkpoint/best.pt")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Re-score every run one after another; a failed run is recorded and the rest go on."""
    arguments = parse(argv)
    arguments.out.mkdir(parents=True, exist_ok=True)
    failed = []
    for run_dir in arguments.runs:
        done_path = arguments.out / run_dir.name / "DONE.json"
        if done_path.is_file():
            continue
        done_path.parent.mkdir(parents=True, exist_ok=True)
        codes = []
        with (done_path.parent / "rescore.log").open("a", encoding="utf-8") as log:
            for command in run_commands(run_dir, arguments):
                codes.append(subprocess.call(command, stdout=log, stderr=subprocess.STDOUT))
        if any(codes):
            failed.append(run_dir.name)
            continue
        done_path.write_text(json.dumps({"run": str(run_dir), "exit_codes": codes}), "utf-8")
    summary = {"runs": [str(run) for run in arguments.runs], "failed": failed}
    (arguments.out / "rescore_summary.json").write_text(json.dumps(summary, indent=1), "utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
