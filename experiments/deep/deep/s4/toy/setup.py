"""Build a small PPO run on the point mass (tests and the dry mode of `deep.s4.train`).

Every number here is a toy setting for a seconds-long CPU run, not a design value.
"""

from dataclasses import dataclass

import torch

from deep.s4.actor import (
    ActionLayout,
    ActorConfig,
    EntropySchedule,
    SpreadCapSchedule,
    SquashedGaussianActor,
)
from deep.s4.constraints import BarrierConstraint
from deep.s4.critic import CriticConfig, PerTermCritic
from deep.s4.ppo import LearnerParts, PpoConfig, PpoLearner, PpoRunner
from deep.s4.toy.point_mass import TOY_TERM_NAMES, PointMassEnvironment


@dataclass(frozen=True)
class ToyRunSize:
    """Size of a toy run: robots, ticks per update and per episode, hidden width."""

    env_count: int = 64
    steps_per_update: int = 32
    episode_ticks: int = 32
    hidden_width: int = 32


def toy_ppo_config(size: ToyRunSize) -> PpoConfig:
    """Return a PPO config sized for the toy run."""
    return PpoConfig(
        env_count=size.env_count,
        steps_per_update=size.steps_per_update,
        epoch_count=5,
        minibatch_count=4,
        clip_ratio=0.2,
        discount=0.95,
        head_discounts={},
        gae_lambda=0.95,
        learning_rate=3e-3,
        desired_kl=None,
        value_loss_weight=1.0,
        value_clip=0.2,
        max_grad_norm=1.0,
        reward_weights={"tracking": 1.0, "precision": 0.5},
        entropy=EntropySchedule(start_coefficient=0.005, end_fraction=0.5, shape="linear"),
        spread_caps=SpreadCapSchedule(
            leg_start_cap=0.8, wheel_start_cap=0.8, end_cap=0.25, end_fraction=0.7, shape="cosine"
        ),
    )


def build_toy_runner(size: ToyRunSize, *, seed: int) -> PpoRunner:
    """Return a runner on the point mass with one leg-group action bounded at 1."""
    torch.manual_seed(seed)
    environment = PointMassEnvironment(size.env_count, size.episode_ticks, seed=seed)
    hidden_sizes = (size.hidden_width, size.hidden_width)
    actor = SquashedGaussianActor(
        environment.actor_observation_size,
        ActionLayout(action_bounds=(1.0,), is_wheel=(False,)),
        ActorConfig(initial_action_std=0.6, action_std_floor=0.02, hidden_sizes=hidden_sizes),
    )
    critic = PerTermCritic(
        environment.critic_observation_size,
        len(TOY_TERM_NAMES),
        CriticConfig(popart_statistics_step=0.1, popart_std_floor=1e-3, hidden_sizes=hidden_sizes),
    )
    constraint = BarrierConstraint(("effort",), {"effort": 0.05}, {"effort": 1.0})
    learner = PpoLearner(
        LearnerParts(actor, critic, constraint), toy_ppo_config(size), TOY_TERM_NAMES
    )
    return PpoRunner(environment, learner)
