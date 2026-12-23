"""Train S4 with PPO on mjlab robots or on the CPU toy point mass."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

from deep.s4.toy import ToyRunSize, build_toy_runner


def run_dry(iteration_count: int, seed: int) -> list[dict[str, object]]:
    """Run the toy loop; return one summary per iteration (losses, term means, spread)."""
    runner = build_toy_runner(ToyRunSize(), seed=seed)
    return [
        {
            "iteration": record.iteration_index,
            "losses": record.losses,
            **record.diagnostics,
            "mean_term_values": record.mean_term_values,
            "action_std": record.action_std,
        }
        for record in runner.train(iteration_count)
    ]


def main() -> int:
    """Parse arguments and run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry", action="store_true", help="toy point mass on the CPU")
    mode.add_argument("--config", type=Path, help="one robot arm in JSON")
    parser.add_argument("--iterations", type=int, default=5, help="dry updates")
    parser.add_argument("--steps", type=int, help="maximum robot PPO updates in this invocation")
    parser.add_argument("--seed", type=int, help="override the configured seed")
    parser.add_argument("--device", help="override the configured device")
    parser.add_argument(
        "--output-dir", type=Path, help="override robot metrics and checkpoint path"
    )
    parser.add_argument("--robot-xml", type=Path, help="override the organiser robot XML path")
    parser.add_argument("--belief-path", type=Path, help="override the frozen S2 export path")
    parser.add_argument("--limiter-path", type=Path, help="override the frozen S3 export path")
    parser.add_argument("--s3-values", type=Path, help="measured B0 values JSON")
    parser.add_argument("--teachers", type=Path, help="teacher asset paths by configured name")
    parser.add_argument("--resume", type=Path, help="resume PPO from a robot checkpoint")
    parser.add_argument("--zero-belief", action="store_true", help="test-only zero S2 output")
    arguments = parser.parse_args()
    if arguments.dry:
        for summary in run_dry(arguments.iterations, arguments.seed or 0):
            print(json.dumps(summary), flush=True)
        return 0
    # Load the robot training stack only in robot mode.
    from deep.s4.robot_config import load_robot_config  # noqa: PLC0415
    from deep.s4.robot_train import run_robot  # noqa: PLC0415

    config = load_robot_config(
        arguments.config, values_path=arguments.s3_values, teachers_path=arguments.teachers
    )
    for name in ("seed", "device", "output_dir"):
        value = getattr(arguments, name)
        if value is not None:
            config = replace(config, **{name: value})
    if arguments.robot_xml is not None:
        config = replace(config, robot=replace(config.robot, robot_xml_path=arguments.robot_xml))
    stage_overrides = {
        name: value
        for name in ("belief_path", "limiter_path")
        if (value := getattr(arguments, name)) is not None
    }
    config = replace(config, stages=replace(config.stages, **stage_overrides))
    run_robot(
        config, steps=arguments.steps, resume=arguments.resume, zero_belief=arguments.zero_belief
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
