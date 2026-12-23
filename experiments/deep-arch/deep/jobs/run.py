"""S2 job 1 entry point (contract E): the graph-v2 job on one node.

python -m deep.training.job.run --rules deep/training/job/rules.json --data <pack or raw dirs>
    --out <job dir>

--data   a pack folder (holds manifest.json) or a comma list of raw collect folders (DP packs them
         into <out>/packed)
--split  split.json (SP, made before submission)
--dry    graph v2 with fake leaves on CPU (deep/jobs/dry.py): the B0 dry run;
         --plant KEY=mode[,KEY=mode]
Resume: run again with the same --out; tasks whose DONE.json passed with the same fingerprint are
skipped.
SIGTERM / SIGUSR1 (slurm --signal=B:TERM@600, forwarded by s2_node.sbatch): no new task starts,
running ones get the stop flag and stop_grace_s to end, then R writes the (partial) report.
Exit 0 = finished with no ALL stop, 1 = finished with an ALL stop or a failed R, 2 = stopped by the
signal.
"""

import argparse
import json
import signal
import sys
from pathlib import Path
from typing import Any

from deep.jobs import dry, gpu_worker, telemetry
from deep.jobs.graph.build import build
from deep.jobs.graph.context import GraphContext, JobInputs
from deep.jobs.graph.rules_loader import RULES_PATH, load_rules
from deep.jobs.scheduling.call import TERMINAL
from deep.jobs.scheduling.scheduler import Scheduler, SchedulerOptions

# The --help first line the cluster docs quote (it was the first docstring line of the old run.py).
HELP_DESCRIPTION = (
    "S2 job 1 entry point (contract E): python -m deep.training.job.run --rules "
    "deep/training/job/rules.json --data <pack or raw dirs> --out <job dir>"
)


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """Return the parsed command line (the flags the cluster scripts pass)."""
    parser = argparse.ArgumentParser(description=HELP_DESCRIPTION)
    parser.add_argument("--rules", default=str(RULES_PATH))
    parser.add_argument("--data", default="")
    parser.add_argument("--split", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--gpus", default=None, help="comma list of card indices (default: 0..expect_gpus-1)"
    )
    parser.add_argument(
        "--cpus", type=int, default=None, help="CPU pool size (default: affinity minus reserve)"
    )
    parser.add_argument("--procs-per-gpu", type=int, default=1, help=">1: MPS clients per card")
    parser.add_argument(
        "--trainer",
        default=gpu_worker.TRAINER,
        help="module:function with the contract C signature",
    )
    parser.add_argument("--dry", action="store_true")
    parser.add_argument(
        "--plant", default="", help="dry run: KEY=fail|raise|transient|hang, comma separated"
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--rules-override", default=None, help="JSON merged on top of rules.json")
    return parser.parse_args(argv)


def job_rules(arguments: argparse.Namespace) -> dict[str, Any]:
    """Return rules.json with the dry-run rules and the --rules-override JSON merged on top."""
    override = json.loads(arguments.rules_override) if arguments.rules_override else {}
    if arguments.dry:
        override = {**dry.DRY_RULES, **override}
    return load_rules(arguments.rules, override)


def setup(arguments: argparse.Namespace) -> tuple[Scheduler, telemetry.Telemetry, Any]:
    """Return (scheduler, telemetry, GPU pool) for the parsed arguments."""
    rules = job_rules(arguments)
    out_dir = Path(arguments.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if arguments.gpus:
        gpus = [int(gpu) for gpu in arguments.gpus.split(",")]
    else:
        gpus = list(range(int(rules.get("expect_gpus", 2))))
    data = [folder for folder in arguments.data.split(",") if folder]
    is_pack = len(data) == 1 and (Path(data[0]) / "manifest.json").exists()
    packed = data[0] if is_pack else None
    if arguments.dry:
        plant = dict(entry.split("=", 1) for entry in arguments.plant.split(",") if entry)
        impl = dry.impl(plant)
        trainer = dry.make_trainer(rules)
        options = gpu_worker.WorkerOptions(trainer=trainer, loader=dry.loader)
        pool = gpu_worker.local_pool(gpus, None, options=options)
    else:
        impl = {}
        pool = gpu_worker.Pool(
            gpus,
            packed or str(out_dir / "packed"),
            procs_per_gpu=arguments.procs_per_gpu,
            options=gpu_worker.WorkerOptions(trainer=arguments.trainer),
        )
    inputs = JobInputs(data=() if packed else tuple(data), packed=packed, split=arguments.split)
    ctx = GraphContext(rules, out_dir, inputs=inputs, gpus=gpus, pool=pool)
    ctx.impl = impl
    options = SchedulerOptions(cpus=arguments.cpus, should_resume=not arguments.no_resume)
    scheduler = Scheduler(build(rules, gpus, impl), ctx, options)
    settings = telemetry.TelemetrySettings(every_s=rules["telemetry_s"], t0=ctx.t0)
    sampler = telemetry.Telemetry(out_dir, gpus, scheduler.progress, settings)
    ctx.telemetry = sampler
    return scheduler, sampler, pool


def main(argv: list[str] | None = None) -> int:
    """Run the job; return 0 (done, no ALL stop), 1 (ALL stop or failed R) or 2 (stopped)."""
    arguments = parse(argv)
    scheduler, sampler, pool = setup(arguments)

    def on_signal(signal_number: int, frame: object) -> None:
        scheduler.stop(signal.Signals(signal_number).name)

    for signal_kind in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(signal_kind, on_signal)
    scheduler.ctx.trap = True
    try:
        state = scheduler.run()
    finally:
        sampler.stop()
        pool.close()
    ctx = scheduler.ctx
    is_report_written = state.get("R") == "PASS"
    summary = {
        "counts": {status: list(state.values()).count(status) for status in TERMINAL},
        "stop": scheduler.stop_reason,
        "all_stop": sorted(ctx.masks["all"]),
        "report": ctx.result("R").get("report"),
        "resumed": len(scheduler.resumed),
    }
    print(json.dumps(summary, indent=1))
    if scheduler.stop_reason:
        return 2
    return 0 if is_report_written and not ctx.masks["all"] else 1


if __name__ == "__main__":
    sys.exit(main())
