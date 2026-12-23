"""Collect rollouts and run PPO updates, applying the G21 spread and entropy schedules."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor

from deep.s4.ppo.environment import TrainingEnvironment
from deep.s4.ppo.learner import PpoLearner
from deep.s4.ppo.rollout import Rollout


@dataclass
class IterationRecord:
    """What one iteration logs: losses, mean tick value per term and the spread per action."""

    iteration_index: int
    losses: dict[str, float]
    mean_term_values: list[float]
    action_std: list[float] = field(default_factory=list)


class PpoRunner:
    """Drive one environment batch with one learner for a fixed number of iterations."""

    def __init__(
        self,
        environment: TrainingEnvironment,
        learner: PpoLearner,
        *,
        schedule_hooks: Sequence[Callable[[float], None]] = (),
    ) -> None:
        self.environment = environment
        self.learner = learner
        # Called with the training fraction each iteration (fading priors and anchors).
        self.schedule_hooks = tuple(schedule_hooks)
        self.actor_observations, self.critic_observations = environment.reset()

    @torch.no_grad()
    def collect(self) -> tuple[Rollout, Tensor]:
        """Run one rollout; return it and the per-term values after its last tick."""
        config, parts = self.learner.config, self.learner.parts
        environment = self.environment
        rollout = Rollout.empty(
            config.steps_per_update,
            config.env_count,
            {
                "actor": environment.actor_observation_size,
                "critic": environment.critic_observation_size,
                "action": parts.actor.action_bounds.shape[0],
                "term": len(environment.term_names),
            },
        )
        action_std = parts.actor.action_std()
        for tick_index in range(config.steps_per_update):
            distribution = parts.actor(self.actor_observations)
            actions, pre_squash = distribution.sample()
            values = parts.critic.values(self.critic_observations)
            rollout.actor_observations[tick_index] = self.actor_observations
            rollout.critic_observations[tick_index] = self.critic_observations
            rollout.pre_squash[tick_index] = pre_squash
            rollout.log_probs[tick_index] = distribution.log_prob(pre_squash)
            rollout.values[tick_index] = values
            step = environment.step(actions, action_std.expand_as(actions))
            # A time-out is not a failure: bootstrap with gamma V(s) as rsl-rl does.
            bootstrap = self.learner.discounts * values * step.time_outs.unsqueeze(1).float()
            rollout.term_values[tick_index] = step.term_values + bootstrap
            rollout.dones[tick_index] = step.dones
            self.actor_observations = step.actor_observations
            self.critic_observations = step.critic_observations
        return rollout, parts.critic.values(self.critic_observations)

    def train(self, iteration_count: int) -> list[IterationRecord]:
        """Run ``iteration_count`` collect-and-update iterations; return their records."""
        config, actor = self.learner.config, self.learner.parts.actor
        records = []
        for iteration_index in range(iteration_count):
            training_fraction = iteration_index / max(iteration_count - 1, 1)
            actor.set_spread_caps(*config.spread_caps.caps_at(training_fraction))
            for schedule_hook in self.schedule_hooks:
                schedule_hook(training_fraction)
            rollout, last_values = self.collect()
            losses = self.learner.update(
                rollout,
                last_values,
                entropy_coefficient=config.entropy.coefficient_at(training_fraction),
            )
            records.append(
                IterationRecord(
                    iteration_index,
                    losses,
                    rollout.term_values.mean(dim=(0, 1)).tolist(),
                    actor.action_std().tolist(),
                )
            )
        return records
