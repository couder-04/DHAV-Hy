"""PPO update with an asymmetric per-term critic (Pipeline pages s4-st-2a, s4-st-4c).

Own code rather than rsl_rl's PPO: rsl_rl 5.4 keeps one value per sample and one GAE, while
S4 needs one value head and one GAE per term (D70, D72), PopArt per head and the cost hooks
of `deep.s4.constraints` (D87).
"""

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from deep.s4.actor.network import SquashedGaussianActor
from deep.s4.constraints.base import ConstraintMethod
from deep.s4.critic.network import PerTermCritic
from deep.s4.ppo.config import PpoConfig
from deep.s4.ppo.diagnostics import kl_percentiles, term_advantage_diagnostics
from deep.s4.ppo.extra_loss import EXTRA_LOSS_PREFIX, ExtraLoss
from deep.s4.ppo.gae import mix_advantages, per_term_gae
from deep.s4.ppo.mirror import MirrorTables, mirror_minibatch
from deep.s4.ppo.optimizer import build_optimizer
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
    estimate_costs: Callable[[Rollout, Tensor], Tensor | None] | None = None


LOG_RATIO_LIMIT = 20.0  # exp(20) ~ 5e8: far outside any clip range, still finite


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
        unknown_discounts = config.head_discounts.keys() - set(term_names)
        if unknown_discounts:
            raise ValueError(f"head discounts name unknown terms: {sorted(unknown_discounts)}")
        if (
            parts.actor.project_action_std
            and not parts.actor.action_std_floor < config.spread_caps.end_cap
        ):
            raise ValueError("action_std_floor must be below the final spread cap")
        self.parts, self.config, self.mirror_tables = parts, config, mirror_tables
        self.term_names = tuple(term_names)
        device = parts.actor.action_bounds.device
        self.reward_weights = torch.tensor(
            [config.reward_weights[name] for name in term_names[:reward_count]],
            dtype=torch.float32,
            device=device,
        )
        self.discounts = torch.tensor(
            [config.head_discounts.get(name, config.discount) for name in term_names],
            dtype=torch.float32,
            device=device,
        )
        # Arms 4-1 / 4-2 add losses; B0 has none, so its optimiser and loss are unchanged.
        self.extra_losses = tuple(extra_losses)
        actor_parameters = list(parts.actor.parameters())
        critic_parameters = list(parts.critic.parameters())
        loss_parameters = []
        for extra_loss in self.extra_losses:
            if isinstance(extra_loss, nn.Module):
                extra_loss.to(device)
            loss_parameters.extend(extra_loss.parameters())
        self.parameters = [*actor_parameters, *critic_parameters, *loss_parameters]
        self.learning_rate = config.initial_actor_learning_rate
        self.optimizer = build_optimizer(
            config, actor_parameters, critic_parameters, loss_parameters
        )
        self.last_kl_percentiles = kl_percentiles([])
        self.last_minibatch_steps = 0
        self.last_actor_minibatch_steps = 0
        self.last_skipped_nonfinite_steps = 0
        self.last_skip_reason: dict | None = None
        self.last_batch_summary: dict | None = None
        self.last_term_advantage_share: dict[str, float] = {}
        self.last_term_advantage_cosine: dict[str, float] = {}

    def advantages_and_returns(
        self, rollout: Rollout, last_values: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return mixed advantage (tick, env), per-term returns and per-term advantages."""
        term_advantages, returns = per_term_gae(
            rollout.term_values,
            rollout.values,
            last_values,
            rollout.dones,
            self.discounts.to(rollout.values),
            gae_lambda=self.config.gae_lambda,
        )
        mixed = mix_advantages(
            term_advantages, self.reward_weights, self.parts.constraint.cost_weights()
        )
        return mixed, returns, term_advantages

    def _filter_nonfinite(
        self, rollout: Rollout, last_values: Tensor
    ) -> tuple[Rollout, Tensor] | None:
        mask = rollout.nonfinite_robot_mask
        if not self.config.drop_nonfinite_samples or mask is None:
            return rollout, last_values
        kept = (~mask).nonzero(as_tuple=True)[0]
        if kept.numel() == 0:
            return None
        if kept.numel() == mask.numel():
            return rollout, last_values
        return rollout.select_robots(kept), last_values.index_select(0, kept)

    def _update_popart_statistics(self, returns: Tensor) -> None:
        if self.config.popart_init_from_first_batch:
            self.parts.critic.heads.update_statistics(returns, init_from_first_batch=True)
        else:
            self.parts.critic.heads.update_statistics(returns)

    def update(
        self,
        rollout: Rollout,
        last_values: Tensor,
        *,
        entropy_coefficient: float,
        critic_only: bool = False,
        adapt_actor_rate: bool = True,
    ) -> dict[str, float]:
        """Run PPO over the retained robots and return mean losses and KL."""
        totals = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0}
        self.last_minibatch_steps = 0
        self.last_actor_minibatch_steps = 0
        self.last_skipped_nonfinite_steps = 0
        self.last_skip_reason: dict | None = None
        filtered = self._filter_nonfinite(rollout, last_values)
        if filtered is None:
            self.last_kl_percentiles = kl_percentiles([])
            self.last_term_advantage_share = dict.fromkeys(self.term_names, 0.0)
            self.last_term_advantage_cosine = dict.fromkeys(self.term_names, 0.0)
            return totals
        rollout, last_values = filtered
        batch = self._prepare_batch(rollout, last_values, critic_only=critic_only)
        self._update_popart_statistics(batch["returns"])
        kl_samples: list[Tensor] = []
        adaptation = self.config.kl_adaptation if adapt_actor_rate and not critic_only else "off"
        limit = None if critic_only else self.config.kl_early_stop
        kl_sum, kl_count = 0.0, 0
        actor_stopped = critic_only
        for minibatch in self._minibatches(batch):
            record_kl = kl_samples if (not actor_stopped or critic_only) else None
            losses = self._losses(minibatch, critic_only=actor_stopped, kl_samples=record_kl)
            if not actor_stopped and (limit is not None or adaptation == "update"):
                sample_count = kl_samples[-1].numel()
                if math.isfinite(float(losses["kl"])):  # a poisoned minibatch is skipped below
                    kl_sum += float(losses["kl"]) * sample_count
                    kl_count += sample_count
                if limit is not None and kl_sum / kl_count > limit:
                    if not self.config.kl_early_stop_actor_only:
                        break
                    actor_stopped = True
            if not self._minibatch_step(losses, entropy_coefficient, critic_only=actor_stopped):
                continue  # skipped: its non-finite losses stay out of the update means
            if not actor_stopped and adaptation == "minibatch":
                self._adapt_learning_rate(float(losses["kl"]))
            if not actor_stopped:
                self.last_actor_minibatch_steps += 1
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach())
            self.last_minibatch_steps += 1
        if adaptation == "update" and kl_count:
            self._adapt_learning_rate(kl_sum / kl_count)
        self.last_kl_percentiles = kl_percentiles(kl_samples)
        means = {name: value / max(self.last_minibatch_steps, 1) for name, value in totals.items()}
        if kl_count:
            means["kl"] = kl_sum / kl_count
        return means

    def _minibatches(self, batch: dict[str, Tensor]) -> Iterator[dict[str, Tensor]]:
        for _ in range(self.config.epoch_count):
            advantages = batch["advantages"]
            order = torch.randperm(advantages.shape[0], device=advantages.device)
            for indices in order.chunk(self.config.minibatch_count):
                minibatch = {name: values[indices] for name, values in batch.items()}
                if self.mirror_tables is not None:
                    minibatch = mirror_minibatch(minibatch, self.mirror_tables)
                yield minibatch

    def _prepare_batch(
        self, rollout: Rollout, last_values: Tensor, *, critic_only: bool
    ) -> dict[str, Tensor]:
        mixed, returns, term_advantages = self.advantages_and_returns(rollout, last_values)
        if not critic_only and self.parts.estimate_costs is not None:
            estimated_costs = self.parts.estimate_costs(rollout, returns)
            if estimated_costs is not None:
                self.parts.constraint.update(estimated_costs)
                mixed = mix_advantages(
                    term_advantages, self.reward_weights, self.parts.constraint.cost_weights()
                )
        if self.config.drop_nonfinite_samples and mixed.numel() == 1:
            std = mixed.new_zeros(())
        else:
            std = mixed.std()
        mixed = (mixed - mixed.mean()) / (std + 1e-8)
        with torch.no_grad():
            signed_weights = torch.cat(
                (
                    self.reward_weights.to(term_advantages),
                    -self.parts.constraint.cost_weights().to(term_advantages),
                )
            )
            (
                self.last_term_advantage_share,
                self.last_term_advantage_cosine,
            ) = term_advantage_diagnostics(term_advantages, signed_weights, mixed, self.term_names)
        batch = rollout.flatten(mixed, returns)
        self.last_batch_summary = _batch_summary(batch)
        reward_count = self.reward_weights.shape[0]
        batch["cost_advantages"] = term_advantages[..., reward_count:].reshape(
            batch["advantages"].shape[0], -1
        )
        if self.config.kl_estimator == "analytic":
            with torch.no_grad():
                old_distribution = self.parts.actor(batch["actor_observations"])
            batch["old_mean"] = old_distribution.mean
            batch["old_pre_squash_std"] = old_distribution.pre_squash_std
        if self.config.recompute_mirrored_old_log_probs and self.mirror_tables is not None:
            with torch.no_grad():
                mirrored_obs = self.mirror_tables.actor_observations.apply(
                    batch["actor_observations"]
                )
                mirrored_z = self.mirror_tables.actions.apply(batch["pre_squash"])
                mirrored_distribution = self.parts.actor(mirrored_obs)
                batch["mirrored_old_log_probs"] = mirrored_distribution.log_prob(mirrored_z)
                if self.config.kl_estimator == "analytic":
                    batch["mirrored_old_mean"] = mirrored_distribution.mean
                    batch["mirrored_old_pre_squash_std"] = mirrored_distribution.pre_squash_std
        return batch

    def _value_loss(self, minibatch: dict[str, Tensor]) -> Tensor:
        heads = self.parts.critic.heads
        predicted = self.parts.critic(minibatch["critic_observations"])
        targets = heads.normalise(minibatch["returns"])
        unclipped_loss = (predicted - targets).square()
        if not self.config.use_value_clip:
            return unclipped_loss.mean()
        old = heads.normalise(minibatch["old_values"])
        clipped = old + (predicted - old).clamp(-self.config.value_clip, self.config.value_clip)
        return torch.maximum(unclipped_loss, (clipped - targets).square()).mean()

    def _sample_kl(
        self,
        new_mean: Tensor,
        new_pre_squash_std: Tensor,
        log_ratio: Tensor,
        minibatch: dict[str, Tensor],
    ) -> Tensor:
        use_first_half = self.config.use_unmirrored_kl and self.mirror_tables is not None
        if self.config.kl_estimator == "analytic":
            if "old_mean" not in minibatch or "old_pre_squash_std" not in minibatch:
                raise ValueError(
                    "analytic KL requires old_mean and old_pre_squash_std in minibatch"
                )
            old_mean = minibatch["old_mean"]
            old_std = minibatch["old_pre_squash_std"]
            cur_mean = new_mean.detach()
            cur_std = new_pre_squash_std.detach()
            if use_first_half:
                old_mean, old_std = old_mean.chunk(2)[0], old_std.chunk(2)[0]
                cur_mean, cur_std = cur_mean.chunk(2)[0], cur_std.chunk(2)[0]
            log_std_ratio = torch.log(cur_std / old_std)
            variance_term = (old_std.square() + (old_mean - cur_mean).square()) / (
                2.0 * cur_std.square()
            )
            return (log_std_ratio + variance_term - 0.5).sum(dim=-1).clamp(min=0.0)
        kl_log_ratio = log_ratio.detach()
        if use_first_half:
            kl_log_ratio = kl_log_ratio.chunk(2)[0]
        return (kl_log_ratio.exp() - 1) - kl_log_ratio

    def _losses(
        self,
        minibatch: dict[str, Tensor],
        *,
        critic_only: bool = False,
        kl_samples: list[Tensor] | None = None,
    ) -> dict[str, Tensor]:
        with torch.set_grad_enabled(torch.is_grad_enabled() and not critic_only):
            distribution = self.parts.actor(minibatch["actor_observations"])
            log_ratio = distribution.log_prob(minibatch["pre_squash"]) - minibatch["old_log_probs"]
            entropy = distribution.entropy().mean()
        sample_kl = self._sample_kl(
            distribution.mean, distribution.pre_squash_std, log_ratio, minibatch
        )
        if kl_samples is not None:
            kl_samples.append(sample_kl)
        losses = {
            "value_loss": self._value_loss(minibatch),
            "entropy": entropy,
            "kl": sample_kl.mean(),
        }
        if critic_only:
            return {"policy_loss": entropy.new_zeros(()), **losses}
        # Clamp before exp: far outside the PPO clip range the sample adds no gradient anyway, and
        # one input of ~300 (S2 belief column 135, multi-teacher student, 4 Dec 2026) made
        # exp(log_ratio) overflow on the first actor step, turning every minibatch non-finite.
        ratio = log_ratio.clamp(-LOG_RATIO_LIMIT, LOG_RATIO_LIMIT).exp()
        advantages = minibatch["advantages"]
        clip = self.config.clip_ratio
        surrogate = torch.minimum(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages)
        losses = {
            "policy_loss": -surrogate.mean()
            + self.parts.constraint.extra_policy_loss(ratio, minibatch["cost_advantages"]),
            **losses,
        }
        if self.config.action_std_penalty_weight > 0.0:
            excess = (self.parts.actor.action_std() - self.config.action_std_penalty_target).clamp(
                min=0.0
            )
            losses["action_std_penalty"] = (
                self.config.action_std_penalty_weight * excess.square().sum()
            )
        for extra_loss in self.extra_losses:
            for name, value in extra_loss(minibatch, distribution, self.parts.actor).items():
                losses[EXTRA_LOSS_PREFIX + name] = value
        return losses

    def _minibatch_step(
        self,
        losses: dict[str, Tensor],
        entropy_coefficient: float,
        *,
        critic_only: bool,
    ) -> bool:
        """Apply one optimizer step; return False when it was skipped for a non-finite gradient."""
        loss = self.config.value_loss_weight * losses["value_loss"]
        if not critic_only:
            loss = losses["policy_loss"] + loss - entropy_coefficient * losses["entropy"]
            if "action_std_penalty" in losses:
                loss = loss + losses["action_std_penalty"]
            for name, value in losses.items():
                if name.startswith(EXTRA_LOSS_PREFIX):
                    loss = loss + value
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(self.parameters, self.config.max_grad_norm)
        if not torch.isfinite(gradient_norm):
            self._record_skip(losses)
            # One poisoned minibatch (multi-teacher student, 4 Dec 2026: actor weights turned NaN
            # on the first actor step) must not overwrite every weight; skip it and count it.
            self.optimizer.zero_grad(set_to_none=True)
            self.last_skipped_nonfinite_steps += 1
            return False
        self.optimizer.step()
        if not critic_only:
            self.parts.actor.project_spread()
        return True

    def _record_skip(self, losses: dict[str, Tensor]) -> None:
        """Keep what made the last skipped minibatch non-finite, for the update's diagnostics."""
        actor = self.parts.actor.parameters()
        critic = self.parts.critic.parameters()

        def all_finite(parameters) -> bool:  # noqa: ANN001 (an iterator of nn.Parameter)
            return all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in parameters)

        self.last_skip_reason = {
            "nonfinite_losses": [k for k, v in losses.items() if not torch.isfinite(v).all()],
            "actor_gradient_finite": all_finite(actor),
            "critic_gradient_finite": all_finite(critic),
        }

    def set_actor_learning_rate(self, learning_rate: float) -> None:
        """Set the actor rate, shared with the critic in legacy mode."""
        self.learning_rate = learning_rate
        self.optimizer.param_groups[0]["lr"] = learning_rate

    def _adapt_learning_rate(self, kl: float) -> None:
        target = self.config.desired_kl
        if target is None or self.config.actor_learning_rate == 0:
            return
        lower, upper = KL_RATE_BOUNDS
        learning_rate = self.learning_rate
        if kl > 2.0 * target:
            learning_rate = max(lower, learning_rate / KL_RATE_FACTOR)
        elif kl < 0.5 * target and (kl > 0.0 or not self.config.adapt_only_on_positive_kl):
            learning_rate = min(upper, learning_rate * KL_RATE_FACTOR)
        self.set_actor_learning_rate(learning_rate)


def _batch_summary(batch: dict[str, Tensor]) -> dict:
    """Return the extremes that can turn a PPO loss non-finite (logged with every update)."""
    observations = batch["actor_observations"]
    finite = torch.isfinite(observations)
    column_max = observations.abs().where(finite, torch.zeros_like(observations)).amax(dim=0)
    return {
        "actor_observation_abs_max": float(column_max.max()),
        "actor_observation_argmax_column": int(column_max.argmax()),
        "actor_observation_nonfinite": int((~finite).sum()),
        "old_log_prob_min": float(batch["old_log_probs"].min()),
        "advantages_finite": bool(torch.isfinite(batch["advantages"]).all()),
        "returns_finite": bool(torch.isfinite(batch["returns"]).all()),
    }
