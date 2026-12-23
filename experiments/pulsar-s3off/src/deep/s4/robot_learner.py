"""Build the actor, critic and constraint for S4 robot PPO."""

from collections.abc import Callable
from dataclasses import replace

import torch
from torch import Tensor

from deep.s4.constraints import BarrierConstraint
from deep.s4.constraints.base import ConstraintMethod
from deep.s4.constraints.methods import (
    BarrierCatConstraint,
    CatConstraint,
    IpoConstraint,
    P3oConstraint,
    PidConfig,
    PidLagrangian,
)
from deep.s4.mirror_table import mirror_tables
from deep.s4.observations.privileged import privileged_state_size
from deep.s4.ppo.learner import PpoLearner
from deep.s4.ppo.mirror import MirrorTable
from deep.s4.ppo.rollout import Rollout
from deep.s4.robot_config import ConstraintConfig, RobotTrainConfig
from deep.s4.terms import COST_TERM_NAMES, REWARD_TERM_NAMES
from deep.s4.wiring import RobotLearnerSpec, build_robot_learner_parts
from deep.s4.worlds.planner import WORLD_COLUMNS


def _cost_vector(values: dict[str, float]) -> Tensor:
    if set(values) != set(COST_TERM_NAMES):
        raise ValueError("per-cost values must cover exactly the S4 cost terms")
    return torch.tensor([values[name] for name in COST_TERM_NAMES], dtype=torch.float32)


def build_constraint(config: ConstraintConfig, device: str) -> ConstraintMethod:
    """Construct the selected constraint in S4 cost registry order."""
    params = config.parameters
    budgets = _cost_vector(config.budgets)
    match config.method:
        case "barrier":
            return BarrierConstraint(COST_TERM_NAMES, params["weights"], config.budgets)
        case "pid_lagrangian":
            method = PidLagrangian(budgets, PidConfig(**params))
        case "ipo":
            method = IpoConstraint(budgets, **params)
        case "p3o":
            method = P3oConstraint(budgets, **params)
        case "cat" | "barrier+cat":
            thresholds = budgets if config.method == "cat" else _cost_vector(params["thresholds"])
            cat = CatConstraint(
                thresholds,
                scales=_cost_vector(params["scales"]),
                max_probabilities=_cost_vector(params["max_probabilities"]),
            ).to(device)
            if config.method == "barrier+cat":
                return BarrierCatConstraint(COST_TERM_NAMES, params["weights"], config.budgets, cat)
            return cat
        case _:
            raise ValueError(f"unknown S4 constraint method {config.method!r}")
    return method.to(device)


def _episode_cost_estimator(reward_count: int) -> Callable[[Rollout, Tensor], Tensor | None]:
    """Return the per-episode cost estimate; costs start after all reward heads (extras too)."""

    def episode_costs(rollout: Rollout, returns: Tensor) -> Tensor | None:
        if rollout.episode_starts is None:
            return None
        costs = returns[..., reward_count:][rollout.episode_starts]
        return costs.mean(dim=0) if costs.shape[0] else None

    return episode_costs


def _learner(
    config: RobotTrainConfig,
    spec: RobotLearnerSpec,
    constraint: ConstraintMethod,
    columns: tuple[int, ...] | None = None,
) -> PpoLearner:
    parts = build_robot_learner_parts(spec, constraint=constraint)
    parts.actor.to(config.device)
    parts.critic.to(config.device)
    tables = None
    if config.mirror:
        tables = mirror_tables(
            include_wheel_terrain_height=config.wheel_terrain_height,
            world_columns=WORLD_COLUMNS,
        )
        if columns is not None:
            critic = tables.critic_observations
            indices = {column: index for index, column in enumerate(columns)}
            actor = MirrorTable(
                tuple(indices[critic.permutation[column]] for column in columns),
                tuple(critic.signs[column] for column in columns),
            )
            tables = replace(tables, actor_observations=actor)
    return PpoLearner(
        replace(parts, estimate_costs=_episode_cost_estimator(len(config.reward_term_names))),
        config.training_ppo,
        config.reward_term_names + COST_TERM_NAMES,
        mirror_tables=tables,
    )


def robot_learner_spec(config: RobotTrainConfig, actor_observation_size: int) -> RobotLearnerSpec:
    """Specify the actor and critic from the training settings and the actor layout width."""
    return RobotLearnerSpec(
        actor_observation_size=actor_observation_size,
        critic_observation_size=(
            actor_observation_size
            + privileged_state_size()
            + len(WORLD_COLUMNS)
            + 4 * config.wheel_terrain_height
        ),
        leg_action_bound=config.robot.leg_action_bound,
        actor=config.actor,
        critic=config.critic,
        barrier_weights={},
        cost_budgets=config.constraint.budgets,
        extra_reward_term_names=config.reward_term_names[len(REWARD_TERM_NAMES) :],
    )
