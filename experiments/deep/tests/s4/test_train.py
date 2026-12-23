"""Check the S4 training wiring: the dry loop on the toy, and B0's robot learner parts."""

import traceback

import torch

from deep.s4.actor import ActorConfig, parameter_count
from deep.s4.critic import CriticConfig
from deep.s4.terms import COST_TERM_NAMES, TERM_NAMES
from deep.s4.train import run_dry
from deep.s4.wiring import RobotLearnerSpec, build_robot_learner_parts, robot_action_layout


def test_dry_loop_runs():
    summaries = run_dry(2, seed=0)
    assert [summary["iteration"] for summary in summaries] == [0, 1]
    assert all(
        torch.isfinite(torch.tensor(list(summary["losses"].values()))).all()
        for summary in summaries
    )


def test_robot_learner_parts():
    layout = robot_action_layout(4.0)
    assert layout.action_bounds[3] == 9.0 and layout.action_bounds[0] == 4.0
    assert sum(layout.is_wheel) == 4 and layout.is_wheel[15]
    spec = RobotLearnerSpec(
        actor_observation_size=210,
        critic_observation_size=400,
        leg_action_bound=4.0,
        actor=ActorConfig(initial_action_std=1.0, action_std_floor=0.01),
        critic=CriticConfig(popart_statistics_step=0.01, popart_std_floor=1e-3, hidden_sizes=(16,)),
        barrier_weights=dict.fromkeys(COST_TERM_NAMES, 1.0),
        cost_budgets=dict.fromkeys(COST_TERM_NAMES, 0.0),
    )
    parts = build_robot_learner_parts(spec)
    assert parts.critic.values(torch.zeros(2, 400)).shape == (2, len(TERM_NAMES))
    actions = parts.actor.act_deterministic(torch.zeros(2, 210))
    assert actions.shape == (2, 16)
    # D100 states about 274 k for 512-256-128 on ~210 inputs (mean head, plus 16 spreads).
    assert abs(parameter_count(parts.actor) - 274_000) < 5_000


def run():
    results = []
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                check()
                results.append((name, "pass", ""))
            except Exception:
                results.append((name, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    for name, status, note in run():
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
