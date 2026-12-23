"""PPO update with an asymmetric per-term critic (Pipeline pages s4-st-2a, s4-st-4c).

Own code rather than rsl_rl's PPO: rsl_rl 5.4 keeps one value per sample and one GAE, while
S4 needs one value head and one GAE per term (D70, D72), PopArt per head and the cost hooks
of `deep.s4.constraints` (D87).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from deep.s4.actor.network import SquashedGaussianActor
from deep.s4.constraints.base import ConstraintMethod
from deep.s4.critic.network import PerTermCritic
from deep.s4.ppo.config import PpoConfig
from deep.s4.ppo.extra_loss import EXTRA_LOSS_PREFIX, ExtraLoss
from deep.s4.ppo.gae import mix_advantages, per_term_gae
from deep.s4.ppo.mirror import MirrorTables, mirror_minibatch
from deep.s4.ppo.rollout import Rollout

# rsl-rl's adaptive learning-rate rule (not a design value): factor and bounds.
KL_RATE_FACTOR = 1.5
KL_RATE_BOUNDS = (1e-5, 1e-2)


@dataclass(frozen=True)
class LearnerParts:
    """The networks and the cost method one learner trains."""

    actor: SquashedGaussianActor
    critic: PerTermCritic
    constraint: ConstraintMethod


class PpoLearner:
    """Run PPO epochs over one rollout and keep the optimiser state."""

    def __init__(
        self,
        parts: LearnerParts,
        config: PpoConfig,
        term_names: tuple[str, ...],
        *,
        mirror_tables: MirrorTables | None = None,
        extra_losses: Sequence[ExtraLoss] = (),
    ) -> None:
        reward_count = len(config.reward_weights)
        self.parts, self.config, self.mirror_tables = parts, config, mirror_tables
        self.reward_weights = torch.tensor(
            [config.reward_weights[name] for name in term_names[:reward_count]]
        )
        self.discounts = torch.tensor(
            [config.head_discounts.get(name, config.discount) for name in term_names]
        )
        # Arms 4-1 / 4-2 add losses; B0 has none, so its optimiser and loss are unchanged.
        self.extra_losses = tuple(extra_losses)
        parameters = [*parts.actor.parameters(), *parts.critic.parameters()]
        for extra_loss in self.extra_losses:
            parameters += list(extra_loss.parameters())
        self.parameters = parameters
        self.learning_rate = config.learning_rate
        self.optimizer = torch.optim.Adam(parameters, lr=config.learning_rate)

    def advantages_and_returns(
        self, rollout: Rollout, last_values: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return mixed advantage (tick, env), per-term returns and per-term advantages."""
        term_advantages, returns = per_term_gae(
            rollout.term_values,
            rollout.values,
            last_values,
            rollout.dones,
            self.discounts,
            gae_lambda=self.config.gae_lambda,
        )
        mixed = mix_advantages(
            term_advantages, self.reward_weights, self.parts.constraint.cost_weights()
        )
        return mixed, returns, term_advantages

    def update(
        self, rollout: Rollout, last_values: Tensor, *, entropy_coefficient: float
    ) -> dict[str, float]:
        """Run every epoch and minibatch; return mean losses and the last KL."""
        mixed, returns, term_advantages = self.advantages_and_returns(rollout, last_values)
        mixed = (mixed - mixed.mean()) / (mixed.std() + 1e-8)
        batch = rollout.flatten(mixed, returns)
        reward_count = self.reward_weights.shape[0]
        batch["cost_advantages"] = term_advantages[..., reward_count:].reshape(
            batch["advantages"].shape[0], -1
        )
        self.parts.critic.heads.update_statistics(batch["returns"])
        totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0}
        step_count = 0
        for _ in range(self.config.epoch_count):
            order = torch.randperm(batch["advantages"].shape[0])
            for indices in order.chunk(self.config.minibatch_count):
                minibatch = {name: values[indices] for name, values in batch.items()}
                if self.mirror_tables is not None:
                    minibatch = mirror_minibatch(minibatch, self.mirror_tables)
                losses = self._minibatch_step(minibatch, entropy_coefficient)
                for name, value in losses.items():
                    totals[name] = totals.get(name, 0.0) + value
                step_count += 1
        return {name: value / step_count for name, value in totals.items()}

    def _losses(self, minibatch: dict[str, Tensor]) -> dict[str, Tensor]:
        distribution = self.parts.actor(minibatch["actor_observations"])
        log_probs = distribution.log_prob(minibatch["pre_squash"])
        log_ratio = log_probs - minibatch["old_log_probs"]
        ratio = log_ratio.exp()
        advantages = minibatch["advantages"]
        clip = self.config.clip_ratio
        surrogate = torch.minimum(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages)
        heads = self.parts.critic.heads
        predicted = self.parts.critic(minibatch["critic_observations"])
        targets = heads.normalise(minibatch["returns"])
        old = heads.normalise(minibatch["old_values"])
        clipped = old + (predicted - old).clamp(-self.config.value_clip, self.config.value_clip)
        value_loss = torch.maximum(
            (predicted - targets).square(), (clipped - targets).square()
        ).mean()
        losses = {
            "policy_loss": -surrogate.mean()
            + self.parts.constraint.extra_policy_loss(ratio, minibatch["cost_advantages"]),
            "value_loss": value_loss,
            "entropy": distribution.entropy().mean(),
            "kl": ((ratio - 1) - log_ratio).mean().detach(),
        }
        for extra_loss in self.extra_losses:
            for name, value in extra_loss(minibatch, distribution, self.parts.actor).items():
                losses[EXTRA_LOSS_PREFIX + name] = value
        return losses

    def _minibatch_step(
        self, minibatch: dict[str, Tensor], entropy_coefficient: float
    ) -> dict[str, float]:
        losses = self._losses(minibatch)
        loss = (
            losses["policy_loss"]
            + self.config.value_loss_weight * losses["value_loss"]
            - entropy_coefficient * losses["entropy"]
        )
        for name, value in losses.items():
            if name.startswith(EXTRA_LOSS_PREFIX):
                loss = loss + value
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters, self.config.max_grad_norm)
        self.optimizer.step()
        self._adapt_learning_rate(float(losses["kl"]))
        return {name: float(value.detach()) for name, value in losses.items()}

    def _adapt_learning_rate(self, kl: float) -> None:
        target = self.config.desired_kl
        if target is None:
            return
        lower, upper = KL_RATE_BOUNDS
        if kl > 2.0 * target:
            self.learning_rate = max(lower, self.learning_rate / KL_RATE_FACTOR)
        elif kl < 0.5 * target:
            self.learning_rate = min(upper, self.learning_rate * KL_RATE_FACTOR)
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate
