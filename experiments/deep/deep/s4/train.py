"""Train S4 with PPO. ``--dry`` runs the whole loop on the CPU toy point mass.

Usage: python -m deep.s4.train --dry [--iterations N] [--seed S]

Robot mode is not wired yet. Built and CPU-tested: the mjlab reader (`deep.s4.env.mjlab_reader`)
and the state builder (`deep.s4.env.state_builder`). Missing: the robot environment loop (mjlab env
step, commands, worlds, S2 belief stage, reward terms per tick), which needs a GPU to check and the
required config values the design leaves open; robot mode stops with that message.
"""

import argparse
import json

from deep.s4.toy import ToyRunSize, build_toy_runner


def run_dry(iteration_count: int, seed: int) -> list[dict[str, object]]:
    """Run the toy loop; return one summary per iteration (losses, term means, spread)."""
    runner = build_toy_runner(ToyRunSize(), seed=seed)
    return [
        {
            "iteration": record.iteration_index,
            "losses": record.losses,
            "mean_term_values": record.mean_term_values,
            "action_std": record.action_std,
        }
        for record in runner.train(iteration_count)
    ]


def main() -> int:
    """Parse arguments and run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry", action="store_true", help="toy point mass on the CPU")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    if not arguments.dry:
        parser.error(
            "robot training needs the robot environment loop (mjlab env step + commands + worlds"
            " + S2 belief + reward terms; GPU), not built yet; use --dry"
        )
    for summary in run_dry(arguments.iterations, arguments.seed):
        print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
