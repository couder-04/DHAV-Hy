"""``python -m deep.s4.smoke``: steps/s and peak VRAM of the S4 tick pipeline for N robots.

Example (one GPU, inside the S4 venv)::

    python -m deep.s4.smoke --robot-xml /path/dhav1w.xml \
        --default-joint-positions 0,0.65,-1.44,0,... --self-clearance-margin-m 0 \
        --leg-action-bound 4.0 --robot-count 4096 --steps 200 --warmup-steps 20

Prints one JSON object (the `deep.s4.smoke.loop.time_pipeline` report plus the settings).
"""

import json
from argparse import ArgumentParser, Namespace
from pathlib import Path

from deep.s4.env.config import SELF_CLEARANCE_MARGIN_M, S4EnvConfig
from deep.s4.smoke.loop import SmokeRun, profile_pipeline, time_pipeline
from deep.s4.smoke.mjlab_pipeline import build_mjlab_pipeline


def parse_arguments(argv: list[str] | None = None) -> Namespace:
    """Parse the CLI; robot file, stance, margin and action bound are required."""
    parser = ArgumentParser(description="Time mjlab -> reader -> state builder -> terms.")
    parser.add_argument("--robot-xml", type=Path, required=True)
    parser.add_argument("--default-joint-positions", required=True, help="16 comma-separated rad")
    parser.add_argument(
        "--self-clearance-margin-m", type=float, default=SELF_CLEARANCE_MARGIN_M
    )  # 0: MULTICCD on (user 1 Dec)
    parser.add_argument("--leg-action-bound", type=float, required=True)
    parser.add_argument("--integrator", choices=("euler", "implicitfast"), default="implicitfast")
    parser.add_argument("--contacts-per-robot", type=int, help="mjlab nconmax (default: heuristic)")
    parser.add_argument(
        "--constraints-per-robot", type=int, help="mjlab njmax (default: heuristic)"
    )
    parser.add_argument("--robot-count", type=int, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, help="also write the JSON report here")
    parser.add_argument("--profile-trace", type=Path, help="also capture a torch profiler trace")
    return parser.parse_args(argv)


def env_config_from_arguments(arguments: Namespace) -> S4EnvConfig:
    """Return the S4 environment settings the CLI was given."""
    stance_rad = tuple(float(value) for value in arguments.default_joint_positions.split(","))
    return S4EnvConfig(
        robot_xml_path=arguments.robot_xml,
        default_joint_positions_rad=stance_rad,
        integrator=arguments.integrator,
        self_clearance_margin_m=arguments.self_clearance_margin_m,
        leg_action_bound=arguments.leg_action_bound,
        contacts_per_robot=arguments.contacts_per_robot,
        constraints_per_robot=arguments.constraints_per_robot,
    )


def main(argv: list[str] | None = None) -> dict:
    """Build the pipeline, time it, print and return the report."""
    arguments = parse_arguments(argv)
    config = env_config_from_arguments(arguments)
    run = SmokeRun(
        env_count=arguments.robot_count,
        step_count=arguments.steps,
        warmup_steps=arguments.warmup_steps,
        device=arguments.device,
    )
    pipeline = build_mjlab_pipeline(config, run.env_count, run.device)
    report = time_pipeline(pipeline, run) | {
        "robot_xml": str(config.robot_xml_path),
        "integrator": config.integrator,
        "decimation": config.decimation,
        "self_clearance_margin_m": config.self_clearance_margin_m,
        "contacts_per_robot": config.contacts_per_robot,
        "constraints_per_robot": config.constraints_per_robot,
    }
    if arguments.profile_trace is not None:
        report["profile"] = profile_pipeline(pipeline, run, str(arguments.profile_trace))
    text = json.dumps(report, indent=2)
    print(text)
    if arguments.output is not None:
        arguments.output.write_text(text + "\n", encoding="utf-8")
    return report
