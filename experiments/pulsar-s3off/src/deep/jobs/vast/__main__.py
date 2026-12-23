"""vast.ai job plan (dry run unless ``--execute``).

``python -m deep.jobs.vast <job.json> --staging <new dir> --offer-id N --instance-id M
--ssh-target "PORT HOST" [--phase {find,create,launch,fetch} --execute]``

or, from a machine preset (presets.py), with the required cost limits:

``python -m deep.jobs.vast --preset box_a --source source.json --max-dollars-per-hour D
--max-hours H [--interruptible] [--gpus RTX_PRO_6000_WS,H100_SXM] ...``

The job JSON holds ``VastJob`` fields, the source JSON ``RunSource`` fields (no secrets).
Secret files are named by the environment variables PULSAR_DEPLOY_KEY_PATH,
PULSAR_KAGGLE_CREDENTIALS_PATH and PULSAR_VAST_API_KEY_PATH and are never printed.
"""

import json
from argparse import ArgumentParser, Namespace
from pathlib import Path

from deep.jobs.vast.plan import VastJob, plan_steps, run_plan, stage
from deep.jobs.vast.presets import PRESETS, CostLimits, RunSource, job_from_preset, with_gpus

REQUIRED_BY_PHASE = {
    None: ("staging", "offer_id", "instance_id", "ssh_target"),
    "find": (),
    "create": ("offer_id",),
    "launch": ("staging", "instance_id", "ssh_target"),
    "fetch": ("instance_id",),
}


def build_parser() -> ArgumentParser:
    """Return the command-line parser."""
    parser = ArgumentParser(description="vast.ai job plan (dry run unless --execute).")
    parser.add_argument("job", type=Path, nargs="?", help="a full VastJob JSON")
    parser.add_argument("--preset", choices=sorted(PRESETS))
    parser.add_argument("--source", type=Path, help="RunSource JSON (with --preset)")
    parser.add_argument("--max-dollars-per-hour", type=float, help="required with --preset")
    parser.add_argument("--max-hours", type=float, help="required with --preset")
    parser.add_argument("--interruptible", action="store_true", help="resumable presets only")
    parser.add_argument("--gpus", help="comma list replacing the preset's GPU names")
    parser.add_argument("--staging", type=Path)
    parser.add_argument("--offer-id", type=int)
    parser.add_argument("--instance-id", type=int)
    parser.add_argument("--ssh-target", help='"PORT HOST" from vastai ssh-url')
    parser.add_argument("--phase", choices=("find", "create", "launch", "fetch"))
    parser.add_argument("--execute", action="store_true", help="run the commands")
    return parser


def load_job(parser: ArgumentParser, args: Namespace) -> VastJob:
    """Return the job from its JSON or from a preset plus source and cost limits."""
    if (args.job is None) == (args.preset is None):
        parser.error("give either a job JSON or --preset")
    if args.job is not None:
        with args.job.open(encoding="utf-8") as stream:
            return VastJob(**json.load(stream))
    missing = [
        flag
        for flag, value in (
            ("--source", args.source),
            ("--max-dollars-per-hour", args.max_dollars_per_hour),
            ("--max-hours", args.max_hours),
        )
        if value is None
    ]
    if missing:
        parser.error(f"--preset needs {', '.join(missing)}")
    preset = PRESETS[args.preset]
    if args.gpus:
        preset = with_gpus(preset, tuple(args.gpus.split(",")))
    limits = CostLimits(args.max_dollars_per_hour, args.max_hours, args.interruptible)
    with args.source.open(encoding="utf-8") as stream:
        source = RunSource(**json.load(stream))
    try:
        return job_from_preset(preset, limits, source)
    except ValueError as error:
        parser.error(str(error))


def main(argv: list[str] | None = None) -> None:
    """Stage the setup files and print (or run) the plan."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.execute and args.phase is None:
        parser.error("--execute requires one explicit --phase")
    missing = [
        f"--{name.replace('_', '-')}"
        for name in REQUIRED_BY_PHASE[args.phase]
        if getattr(args, name) is None
    ]
    if missing:
        parser.error(f"missing required arguments: {', '.join(missing)}")
    job = load_job(parser, args)
    steps = plan_steps(
        job, args.staging, (args.offer_id, args.instance_id), args.ssh_target or "0 unused"
    )
    if args.phase in (None, "launch"):
        stage(job, args.staging, args.instance_id)
    if args.phase is not None:
        steps = [step for step in steps if step.phase == args.phase]
    run_plan(steps, is_executed=args.execute)


if __name__ == "__main__":
    main()
