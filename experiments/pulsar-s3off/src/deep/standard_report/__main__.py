"""Write standard S2 tables for a trainer run directory or a training job directory."""

import argparse
from pathlib import Path

from deep.standard_report.data_steps import DataStepOptions
from deep.standard_report.report import REPORT_STEPS, ReportOptions, report_source, write_report
from deep.standard_report.repredict import CheckpointOptions
from deep.standard_report.screen_head_groups import HEAD_GROUP_SETS
from deep.standard_report.state_norm import PERCENTILES
from deep.standard_report.step4 import ScoreOptions


def positive_int(text: str) -> int:
    """Parse a positive count."""
    count = int(text)
    if count < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return count


def parse_bases(pairs: list[str]) -> dict[str, str]:
    """Parse switch=base mappings, rejecting duplicate or malformed entries."""
    bases = {}
    for pair in pairs:
        switch, _, base = pair.partition("=")
        if not switch or not base or "=" in base or switch == base or switch in bases:
            raise ValueError(f"expected a unique switch=base mapping, got {pair!r}")
        bases[switch] = base
    return bases


def build_parser() -> argparse.ArgumentParser:
    """Return arguments shared by report users, including the available table steps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="A run or job directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--data", type=Path, nargs="+", help="Pack, collect root or collect folders"
    )
    parser.add_argument("--split", type=Path)
    parser.add_argument("--steps", choices=REPORT_STEPS, nargs="+", default=REPORT_STEPS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch", type=positive_int, default=CheckpointOptions().batch_size)
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--prior", type=Path, help="Independent train priors.csv for Step 4")
    parser.add_argument(
        "--sigma-floor-diagnostic",
        action="store_true",
        help="Check raw sigma at the final checkpoint",
    )
    parser.add_argument(
        "--fit-prior",
        choices=("trainer", "independent"),
        default="trainer",
        help="prior of the step 4 fit-subset gain: the trainer scalers (old) or the "
        "independent --prior / train-fitted scalers (Q14; trainer-prior gain kept, labelled)",
    )
    parser.add_argument("--best-checkpoint", help="Re-predict from the selected best snapshot")
    parser.add_argument("--delay-diagnostic", action="store_true", help="Record fused W2 resets")
    parser.add_argument("--no-episode-audit", action="store_true")
    parser.add_argument("--state-percentiles", type=float, nargs="+", default=PERCENTILES)
    parser.add_argument("--pair", action="append", default=[], metavar="SWITCH=BASE")
    parser.add_argument("--head-groups", choices=HEAD_GROUP_SETS)
    parser.add_argument("--screen-summary", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Resolve report options and run the selected steps."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if (args.data is None) != (args.split is None):
        parser.error("--data and --split must be supplied together")
    if args.data is None and set(args.steps) - {"runs"}:
        parser.error("selected steps require --data and --split")
    try:
        bases = parse_bases(args.pair)
    except ValueError as error:
        parser.error(str(error))
    percentiles = tuple(args.state_percentiles)
    if any(not 0 <= value <= 100 for value in percentiles) or len(set(percentiles)) != len(
        percentiles
    ):
        parser.error("--state-percentiles must be distinct values between 0 and 100")
    source = report_source(tuple(args.data), args.split) if args.data else None
    options = ReportOptions(
        steps=tuple(args.steps),
        data=DataStepOptions(args.workers, not args.no_episode_audit),
        scoring=ScoreOptions(
            CheckpointOptions(
                args.device,
                args.batch,
                best_checkpoint=args.best_checkpoint,
                is_delay_diagnostic=args.delay_diagnostic,
            ),
            args.prior,
            percentiles,
            args.sigma_floor_diagnostic,
            args.fit_prior == "independent",
        ),
        bases=bases,
        head_groups=HEAD_GROUP_SETS.get(args.head_groups),
        screen_summary=args.screen_summary,
    )
    write_report(args.folder, args.out, source, options)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
