"""S2 screen job (the simple path that passed end to end): pre-flight -> arms x seeds -> compare.

usage: python -m deep.training.job.screen --pack DIR --split split.json --out DIR [--arms a,b]
       [--seeds 3] [--updates N] [--devices cuda:0,cuda:1] [--per-device 1]
Every run uses trainer.train_run with the same budget; a run already DONE is skipped
(resume = submit again).
"""

import argparse
import json
import multiprocessing as mp
import signal
import sys
from concurrent.futures import Future, ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from types import FrameType
from typing import Any

from deep.experiments import round2
from deep.experiments.e1_arms import SCREEN_ARMS, SCREEN_SEEDS
from deep.training import experiments, sources, trainer

ARMS = SCREEN_ARMS  # read from the experiment registry family (same string, same order)
REFERENCE_ARMS = ("h1", "mlp5")  # every arm is compared with the first of these that finished


@dataclass(frozen=True)
class ScreenData:
    """What every screen run reads: the pack, the split, the data id pre-flight saw, the out dir."""

    pack: str
    split: str
    data_id: str
    out: Path


def run_screen_entry(
    config: dict[str, Any], device: str, data: ScreenData
) -> tuple[str | None, str | None]:
    """Train one run in a worker process; return (run dir, None) or (None, error text)."""
    try:
        # Reopen the verified pack as memory maps. Sending an open source would pickle its arrays.
        source = sources.PackedSource(data.pack, data.split, verify_hashes=False)
        if source.data_id != data.data_id:
            raise ValueError("pack manifest changed after pre-flight")
        run_dir = trainer.train_run(config, source, data.out / "runs" / config["name"], device)
        return str(run_dir), None
    except Exception as error:  # one failed run is masked; the others go on
        return None, f"{type(error).__name__}: {error}"


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """Return the parsed command line (the flags param/s2_screen.sbatch passes)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--config",
        help="base run config json (guesses, features, net, train); arch and seed are set here",
    )
    parser.add_argument("--arms", default=ARMS)
    parser.add_argument("--seeds", type=int, default=SCREEN_SEEDS)
    parser.add_argument("--updates", type=int, default=None)
    parser.add_argument("--devices", default="cuda:0,cuda:1")
    parser.add_argument("--per-device", type=int, default=1)
    # The screen help text is a compatibility fixture: the round 2 flags stay out of it.
    parser.add_argument("--experiment", choices=("round2",), help=argparse.SUPPRESS)
    parser.add_argument("--standard-report", action="store_true", help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.per_device < 1:
        parser.error("--per-device must be at least 1")
    return arguments


def run_configs(arguments: argparse.Namespace) -> list[dict[str, Any]]:
    """Return one config per arm and seed, in complete seed rounds (every arm in each round)."""
    if getattr(arguments, "experiment", None) == "round2":
        return round2.run_configs()
    base = {}
    if arguments.config:
        with open(arguments.config) as file:
            base = json.load(file)
    configs = []
    for seed in range(arguments.seeds):
        for arch in arguments.arms.split(","):
            config = json.loads(json.dumps(base))
            config.update(name=f"{arch}_s{seed}", arch=arch)
            config.setdefault("train", {})["seed"] = seed
            if arguments.updates:
                config["train"]["updates"] = arguments.updates
            configs.append(config)
    return configs


def run_all(
    configs: list[dict[str, Any]], devices: list[str], per_device: int, data: ScreenData
) -> list[tuple[str, str | None, str | None]]:
    """Run every config over the devices round robin; return (name, run dir, error) per run.

    Each device has its own pool of per_device processes; a process runs one training only, so each
    run owns its RNG and CUDA context, including on retries.
    """
    spawn = mp.get_context("spawn")
    with ExitStack() as stack:
        pools = [
            stack.enter_context(
                ProcessPoolExecutor(max_workers=per_device, mp_context=spawn, max_tasks_per_child=1)
            )
            for _ in devices
        ]
        pending: list[tuple[str, Future]] = [
            (config["name"], pool.submit(run_screen_entry, config, device, data))
            for config, (device, pool) in zip(configs, cycle(zip(devices, pools, strict=True)))
        ]
        results = []
        for name, future in pending:
            try:
                run_dir, error = future.result()
            except Exception as raised:  # a crashed worker process fails only its run
                run_dir, error = None, f"{type(raised).__name__}: {raised}"
            results.append((name, run_dir, error))
    return results


def compare_with_reference(done: dict[str, str], seed_count: int) -> dict[str, Any]:
    """Return {run: tallies of the run against the reference arm of the same seed}."""
    comparisons = {}
    for seed in range(seed_count):
        reference_dir = None
        for arm in REFERENCE_ARMS:
            reference_dir = reference_dir or done.get(f"{arm}_s{seed}")
        for name, run_dir in done.items():
            if name.endswith(f"_s{seed}") and run_dir != reference_dir and reference_dir:
                try:
                    comparison = experiments.compare(run_dir, reference_dir, split="val_score")
                    comparisons[name] = comparison.get("tallies")
                except Exception as error:  # a failed comparison is a line of the summary
                    comparisons[name] = f"{type(error).__name__}: {error}"
    return comparisons


def main(argv: list[str] | None = None) -> int:
    """Run the screen; return 0 when at least one run finished, else 1."""
    arguments = parse(argv)
    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    # Pre-flight: hashes and split match; the test set is never opened.
    data_id = sources.PackedSource(arguments.pack, arguments.split).data_id
    data = ScreenData(arguments.pack, arguments.split, data_id, out)
    configs = run_configs(arguments)
    devices = arguments.devices.split(",")
    results = run_all(configs, devices, arguments.per_device, data)
    status = {name: ("done" if run_dir else error) for name, run_dir, error in results}
    done = {name: run_dir for name, run_dir, _ in results if run_dir}
    summary = {"status": status, "compare_vs_ref": compare_with_reference(done, arguments.seeds)}
    with open(out / "screen_summary.json", "w") as file:
        json.dump(summary, file, indent=1, default=str)
    if arguments.standard_report and done:
        from deep.jobs.report.standard_tables import write_screen_tables  # noqa: PLC0415

        write_screen_tables(Path(arguments.pack), Path(arguments.split), out)
    counts = {"runs": len(configs), "done": len(done), "failed": len(configs) - len(done)}
    print(json.dumps(counts))
    return 0 if done else 1


def terminate_workers(signal_number: int, frame: FrameType | None) -> None:
    """On SIGTERM: end every worker process, then exit with 128 + the signal number."""
    for worker in mp.active_children():
        worker.terminate()
    raise SystemExit(128 + signal_number)


def cli(argv: list[str] | None = None) -> int:
    """Run `python -m deep.training.job.screen`: SIGTERM ends the worker processes, then the job."""
    signal.signal(signal.SIGTERM, terminate_workers)
    return main(argv)


if __name__ == "__main__":
    sys.exit(cli())
