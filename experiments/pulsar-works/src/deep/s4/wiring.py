"""Assemble B0's robot learner: actor over the E0 layout, per-term critic, barrier costs."""

from collections.abc import Mapping
from dataclasses import dataclass

from deep.s4.actor import ActionLayout, ActorConfig, SquashedGaussianActor
from deep.s4.constraints import BarrierConstraint
from deep.s4.constraints.base import ConstraintMethod
from deep.s4.critic import CriticConfig, PerTermCritic
from deep.s4.env.config import WHEEL_ACTION_BOUND
from deep.s4.ppo import LearnerParts
from deep.s4.state import JOINT_COUNT, WHEEL_JOINT_INDICES
from deep.s4.terms import COST_TERM_NAMES, TERM_NAMES


@dataclass(frozen=True, kw_only=True)
class RobotLearnerSpec:
    """Everything needed to build B0's networks and cost method for the robot.

    Attributes
    ----------
    actor_observation_size, critic_observation_size : int
        Input widths (210 for E0; critic = actor + privileged state + world values).
    leg_action_bound : float
        Bound B of leg actions (required, `S4EnvConfig.leg_action_bound`).
    actor, critic : ActorConfig, CriticConfig
        Network settings.
    barrier_weights, cost_budgets : Mapping[str, float]
        Weight and budget per cost term name (required).
    extra_reward_term_names : tuple[str, ...]
        Arm-only reward heads (fading priors, D71), placed after the registry's rewards by
        `deep.s4.terms.with_extra_reward_terms`; empty for B0.
    """

    actor_observation_size: int
    critic_observation_size: int
    leg_action_bound: float
    actor: ActorConfig
    critic: CriticConfig
    barrier_weights: Mapping[str, float]
    cost_budgets: Mapping[str, float]
    extra_reward_term_names: tuple[str, ...] = ()


def robot_action_layout(leg_action_bound: float) -> ActionLayout:
    """Return the 16-action layout: legs at the given bound, wheels at 45 / 5 = 9."""
    is_wheel = tuple(index in WHEEL_JOINT_INDICES for index in range(JOINT_COUNT))
    bounds = tuple(WHEEL_ACTION_BOUND if wheel else leg_action_bound for wheel in is_wheel)
    return ActionLayout(action_bounds=bounds, is_wheel=is_wheel)


def build_robot_learner_parts(
    spec: RobotLearnerSpec, *, constraint: ConstraintMethod | None = None
) -> LearnerParts:
    """Return the actor, the critic with one head per registry term, and the barrier."""
    actor = SquashedGaussianActor(
        spec.actor_observation_size, robot_action_layout(spec.leg_action_bound), spec.actor
    )
    head_count = len(TERM_NAMES) + len(spec.extra_reward_term_names)
    critic = PerTermCritic(spec.critic_observation_size, head_count, spec.critic)
    if constraint is None:
        constraint = BarrierConstraint(COST_TERM_NAMES, spec.barrier_weights, spec.cost_budgets)
    return LearnerParts(actor, critic, constraint)
