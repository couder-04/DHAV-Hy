"""The Stage 2 run plan (D20, D21, s2-h1v): write the configs, run one, compare two runs.

The plan is in deep.training.round1_plan, the prediction contract check in prediction_files and the
win rule in run_comparison; this module is their command line and keeps their names for callers.
Deleted 25 Nov (test plan 15.4 / 20.1 #11): fade method A (theory T*), fade method C and the H3
switch (both on the legacy SequenceGuesser GRU / EMA path). train.py refuses those configs.

usage: python -m deep.training.experiments write --out <dir> [--switches factorial|oneoff]
           [--base-fades 1.0,3.0]
       python -m deep.training.experiments write --out <dir> --only nets|fades [--seeds 3]
           [--updates N | --passes 10]
       python -m deep.training.experiments run --data <collect dir> --plan <dir> --index i
           [--device cpu]
       python -m deep.training.experiments run --pack <pack dir> --split <split.json> --plan <dir>
           --index i [--device cuda]
       python -m deep.training.experiments compare --runs <run dir A> <run dir B>
           [--split val|test]   (JSON + a chart)
       python -m deep.training.experiments study --plan <dir>   (one chart per study)
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from deep.experiments.e1_arms import H1_NET, NETS, ROLE
from deep.experiments.legacy_round1 import FADE_PAIRS, H1, SWITCH_OFF, SWITCH_ON
from deep.training.prediction_files import PRED_KEYS, load_pred
from deep.training.round1_plan import (
    RoundBudget,
    fade_round,
    merge,
    net_screen,
    plan,
    trainer_run,
    write,
)
from deep.training.run_comparison import compare

# The round-1 constants are kept here too: callers read them as experiments.NETS and so on.
__all__ = [
    "FADE_PAIRS",
    "H1",
    "H1_NET",
    "NETS",
    "PRED_KEYS",
    "ROLE",
    "SWITCH_OFF",
    "SWITCH_ON",
    "RoundBudget",
    "compare",
    "fade_round",
    "load_pred",
    "merge",
    "net_screen",
    "plan",
    "run",
    "trainer_run",
    "write",
]


def run(
    data: str | None, plan_dir: str | Path, index: int, device: str, sources: tuple = (None, None)
) -> None:
    """Train the plan's index-th config with train.py (from --data, or from (pack, split))."""
    pack, split = sources
    configs = sorted(Path(plan_dir).glob("*.json"))
    config = configs[index]
    out = Path(plan_dir) / "runs" / config.stem
    source = ["--data", data]
    if pack:
        source = ["--pack", pack] + (["--split", split] if split else [])
    command = [sys.executable, "-m", "deep.training.train", *source, "--config", str(config)]
    command += ["--out", str(out), "--device", device]
    subprocess.run(command, check=True)


def parser() -> argparse.ArgumentParser:
    """Return the command-line parser: write, run, compare, study."""
    main_parser = argparse.ArgumentParser()
    commands = main_parser.add_subparsers(dest="cmd", required=True)
    write_parser = commands.add_parser("write")
    write_parser.add_argument("--out", required=True)
    write_parser.add_argument("--switches", default="factorial", choices=["factorial", "oneoff"])
    write_parser.add_argument("--base-fades", default="1.0,3.0")
    # fades: fade runs x seeds + learning curve
    write_parser.add_argument("--only", default="all", choices=["all", "fades", "nets"])
    write_parser.add_argument("--seeds", type=int, default=3)
    write_parser.add_argument("--curve", default="0.25,0.5")
    write_parser.add_argument(
        "--updates", type=int, default=None, help="fixed updates per run (nets, fades)"
    )
    write_parser.add_argument(
        "--passes", type=float, default=10, help="else: passes over the train episodes"
    )
    write_parser.add_argument(
        "--features", default=None, help="Stage 2 feature config as JSON (the same for every arm)"
    )
    run_parser = commands.add_parser("run")
    run_sources = run_parser.add_mutually_exclusive_group(required=True)
    run_sources.add_argument("--data")
    run_sources.add_argument("--pack")
    run_parser.add_argument("--split")
    run_parser.add_argument("--plan", required=True)
    run_parser.add_argument("--index", type=int, required=True)
    run_parser.add_argument("--device", default="cpu")
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("--runs", nargs=2, required=True)
    # test: --final
    compare_parser.add_argument(
        "--split", default="val", choices=["val", "test", "val_score", "val_heldout"]
    )
    study_parser = commands.add_parser("study")
    study_parser.add_argument("--plan", required=True)
    return main_parser


def write_command(arguments: argparse.Namespace) -> None:
    """Write the plan configs the arguments ask for."""
    curve = tuple(float(share) for share in arguments.curve.split(",")) if arguments.curve else ()
    features = json.loads(arguments.features) if arguments.features else None
    budget = RoundBudget(arguments.seeds, curve, arguments.updates, arguments.passes, features)
    plan_options = {}
    if arguments.only == "all":
        base_fades = tuple(float(value) for value in arguments.base_fades.split(","))
        plan_options = dict(base_fades=base_fades, switches=arguments.switches)
    write(arguments.out, only=arguments.only, budget=budget, **plan_options)


def compare_command(arguments: argparse.Namespace) -> None:
    """Compare two runs; write compare.json and its chart next to them."""
    from deep.s2 import plots  # noqa: PLC0415 - matplotlib loads for the chart only

    result = compare(*arguments.runs, split=arguments.split)
    name_a, name_b = Path(arguments.runs[0]).name, Path(arguments.runs[1]).name
    out = Path(arguments.runs[0]).parent / f"compare_{arguments.split}_{name_a}__vs__{name_b}"
    out.mkdir(exist_ok=True)
    with open(out / "compare.json", "w") as file:
        json.dump(result, file, indent=1, default=float)
    plots.plot_compare(result, name_a, name_b, out / "compare.png")


def main() -> None:
    """Run the command line."""
    arguments = parser().parse_args()
    if arguments.cmd == "write":
        write_command(arguments)
    elif arguments.cmd == "run":
        sources = (arguments.pack, arguments.split)
        run(arguments.data, arguments.plan, arguments.index, arguments.device, sources)
    elif arguments.cmd == "compare":
        compare_command(arguments)
    else:
        from deep.s2 import plots  # noqa: PLC0415 - matplotlib loads for the chart only

        print(plots.plot_study(arguments.plan))


if __name__ == "__main__":
    main()
