"""Battery command line.

``python -m deep.s4.battery run <policy dir> --config C.json --out O --arm A --training-seed S
--scripts-dir P --actuator-model sim --gains official``: one battery JSON + CSVs per policy.

``python -m deep.s4.battery compare O1/battery.json O2/battery.json ... --config C.json
--reference-arm A --out comparison.csv``: the win-rule table.

``python -m deep.s4.battery s3-lines <S3 run>/lines --policy NAME``: line outcome counts.
"""

import json
from argparse import ArgumentParser, Namespace
from pathlib import Path

from deep.s4.battery.compare import comparison_table
from deep.s4.battery.config_io import load_battery_config
from deep.s4.battery.organiser_table import organiser_text
from deep.s4.battery.report import read_policy_result, write_csv, write_policy_result
from deep.s4.battery.runner import PolicyLabel, policy_result, run_scenarios
from deep.s4.battery.runtime import BatteryRuntime, RuntimeOptions
from deep.s4.battery.s3_lines import battery_lines, read_line_folder, run_line, summarize_lines
from deep.s4.battery.scenarios import battery_scenarios


def _run(args: Namespace) -> None:
    config = load_battery_config(args.config)
    options = RuntimeOptions(
        scripts_dir=args.scripts_dir,
        output_dir=args.out / "scratch",
        scene_tag=args.name,
        episode_timeout_s=args.episode_timeout_s,
        actuator_model=args.actuator_model,
        gains=args.gains,
    )
    runtime = BatteryRuntime(args.policy_dir, options, config)
    scenarios = battery_scenarios(config, runtime.vx_max_m_s)
    records = run_scenarios(scenarios, runtime.scenario_episode, config)
    line_reports = []
    if config.line_seed_count:
        for kind, line in battery_lines(args.name):
            line_reports.append(
                run_line(
                    kind,
                    line,
                    runtime.line_check,
                    runtime.policy_range.allows,
                    config.line_seed_count,
                )
            )
    label = PolicyLabel(policy=args.name, arm=args.arm, training_seed=args.training_seed)
    result = policy_result(label, records, line_reports, config)
    path = write_policy_result(result, args.out / args.name)
    print(organiser_text(args.name, result["organiser_2026_11_30"]))
    print(json.dumps({"battery_json": str(path), "d77": result["d77"]}, indent=1))


def _compare(args: Namespace) -> None:
    config = load_battery_config(args.config)
    results = [read_policy_result(path) for path in args.results]
    rows = comparison_table(results, args.reference_arm, config.score, config.compare)
    write_csv(args.out, rows)
    for row in rows:
        print(json.dumps(row))


def _s3_lines(args: Namespace) -> None:
    print(json.dumps(summarize_lines(read_line_folder(args.lines_dir), args.policy), indent=1))


def main() -> None:
    """Parse the command line and run one sub-command."""
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("policy_dir", type=Path)
    run.add_argument("--name", required=True)
    run.add_argument("--arm", required=True)
    run.add_argument("--training-seed", required=True)
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--scripts-dir", type=Path, required=True)
    run.add_argument("--actuator-model", required=True)
    run.add_argument("--gains", choices=("policy", "official"), required=True)
    run.add_argument("--episode-timeout-s", type=float, required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("results", type=Path, nargs="+")
    compare.add_argument("--config", type=Path, required=True)
    compare.add_argument("--reference-arm", required=True)
    compare.add_argument("--out", type=Path, required=True)
    lines = commands.add_parser("s3-lines")
    lines.add_argument("lines_dir", type=Path)
    lines.add_argument("--policy", required=True)
    args = parser.parse_args()
    {"run": _run, "compare": _compare, "s3-lines": _s3_lines}[args.command](args)


if __name__ == "__main__":
    main()
