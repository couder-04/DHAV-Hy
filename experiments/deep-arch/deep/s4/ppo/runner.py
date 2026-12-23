"""Collect rollouts and run PPO updates, applying the G21 spread and entropy schedules."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from time import perf_counter

import torch
from torch import Tensor

from deep.s4.ppo.diagnostics import environment_health_diagnostics, speed_diagnostics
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
    environment_metrics: list[float] = field(default_factory=list)
    elapsed_s: float = 0.0
    diagnostics: dict[str, object] = field(default_factory=dict)


class _RolloutAccumulator:
    """Track per-rollout episode durations, environment metrics, and speed samples."""

    def __init__(self, episode_ticks: Tensor) -> None:
        self.episode_ticks = episode_ticks
        self.finished_count = episode_ticks.new_zeros(())
        self.finished_ticks = episode_ticks.new_zeros(())
        self.curr_finished_count = episode_ticks.new_zeros(())
        self.curr_finished_ticks = episode_ticks.new_zeros(())
        self.nonfinite_mask = torch.zeros_like(episode_ticks, dtype=torch.bool)
        self.env_metrics: Tensor | None = None
        self.curr_metrics: Tensor | None = None
        self.achieved_vx: list[Tensor] = []
        self.raw_stick_vx: list[Tensor] = []
        self.speed_bands: list[Tensor] = []
        self.curr_masks: list[Tensor] = []
        self.base_heights_m: list[Tensor] = []
        self.contact_ticks: Tensor | None = None
        self.contact_total = 0
        self.deepak_mk9_names: tuple[str, ...] = ()
        self.deepak_mk9_sums: Tensor | None = None

    def record(self, environment: TrainingEnvironment, dones: Tensor) -> None:
        """Record one environment tick after stepping."""
        self.episode_ticks += 1
        self.finished_ticks += (self.episode_ticks * dones).sum()
        self.finished_count += dones.sum()
        curr_mask = getattr(environment, "last_curriculum_mask", None)
        if curr_mask is not None:
            curr_dones = dones & curr_mask
            self.curr_finished_ticks += (self.episode_ticks * curr_dones).sum()
            self.curr_finished_count += curr_dones.sum()
            self.curr_masks.append(curr_mask)
        self.episode_ticks.masked_fill_(dones, 0)
        nonfinite = getattr(environment, "last_nonfinite_mask", None)
        if nonfinite is not None:
            self.nonfinite_mask |= nonfinite
        self.env_metrics = _accumulate(self.env_metrics, getattr(environment, "last_metrics", None))
        self.curr_metrics = _accumulate(
            self.curr_metrics, getattr(environment, "last_curriculum_metrics", None)
        )
        mk9_terms = getattr(environment, "last_deepak_mk9_terms", None)
        if mk9_terms is not None:
            self.deepak_mk9_names, sums = mk9_terms
            self.deepak_mk9_sums = _accumulate(self.deepak_mk9_sums, sums)
        achieved_vx = getattr(environment, "last_achieved_vx_m_s", None)
        raw_stick_vx = getattr(environment, "last_raw_stick_vx_m_s", None)
        speed_bands = getattr(environment, "last_speed_band_index", None)
        if achieved_vx is not None and raw_stick_vx is not None and speed_bands is not None:
            self.achieved_vx.append(achieved_vx)
            self.raw_stick_vx.append(raw_stick_vx)
            self.speed_bands.append(speed_bands)
        base_height = getattr(environment, "last_base_height_m", None)
        if base_height is not None:
            self.base_heights_m.append(base_height)
        contact_mask = getattr(environment, "last_contact_mask", None)
        if contact_mask is not None:
            delta = contact_mask.sum()
            self.contact_ticks = delta if self.contact_ticks is None else self.contact_ticks + delta
            self.contact_total += contact_mask.numel()

    def finish(
        self, rollout: Rollout
    ) -> tuple[dict[str, object], dict[str, object], dict[str, float | None]]:
        """Populate rollout summaries and return (all_speed, curriculum_speed, health)."""
        rollout.environment_metrics = self.env_metrics
        rollout.curriculum_environment_metrics = self.curr_metrics
        rollout.finished_episode_count = self.finished_count
        rollout.finished_episode_ticks = self.finished_ticks
        if self.curr_masks:
            rollout.curriculum_finished_episode_count = self.curr_finished_count
            rollout.curriculum_finished_episode_ticks = self.curr_finished_ticks
        rollout.nonfinite_robot_mask = self.nonfinite_mask
        all_speed = (
            speed_diagnostics(self.achieved_vx, self.raw_stick_vx, self.speed_bands)
            if self.achieved_vx
            else {}
        )
        curr_speed = PpoRunner._curriculum_speed_diagnostics(
            self.achieved_vx, self.raw_stick_vx, self.speed_bands, self.curr_masks
        )
        health = environment_health_diagnostics(
            self.base_heights_m, self.contact_ticks, self.contact_total
        )
        return all_speed, curr_speed, health


def _accumulate(total: Tensor | None, delta: Tensor | None) -> Tensor | None:
    if delta is None:
        return total
    return delta.clone() if total is None else total + delta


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
        self.episode_ticks = torch.zeros(
            learner.config.env_count, dtype=torch.long, device=self.actor_observations.device
        )
        self.start_update: int | None = None
        self._last_speed_diagnostics: dict[str, object] = {}
        self._last_curriculum_speed_diagnostics: dict[str, object] = {}
        self._last_health_diagnostics: dict[str, float | None] = {}
        self._last_deepak_mk9_terms: dict[str, float] = {}

    @staticmethod
    def _curriculum_speed_diagnostics(
        achieved_vx_samples: list[Tensor],
        raw_stick_vx_samples: list[Tensor],
        speed_band_samples: list[Tensor],
        curr_mask_samples: list[Tensor],
    ) -> dict[str, object]:
        if not achieved_vx_samples or not curr_mask_samples:
            return {}
        achieved = [
            vx[mask] for vx, mask in zip(achieved_vx_samples, curr_mask_samples, strict=True)
        ]
        raw_stick = [
            cmd[mask] for cmd, mask in zip(raw_stick_vx_samples, curr_mask_samples, strict=True)
        ]
        bands = [
            band[mask] for band, mask in zip(speed_band_samples, curr_mask_samples, strict=True)
        ]
        if not any(sample.numel() > 0 for sample in achieved):
            return {}
        return speed_diagnostics(achieved, raw_stick, bands)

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
            device=parts.actor.action_bounds.device,
        )
        episode_starts = rollout.episode_starts
        assert episode_starts is not None
        action_std = parts.actor.action_std()
        discounts = self.learner.discounts.to(rollout.values)
        raw_term_sum = torch.zeros_like(discounts) if config.log_raw_term_values else None
        stats = _RolloutAccumulator(self.episode_ticks)
        for tick_index in range(config.steps_per_update):
            reset_mask = getattr(environment, "last_reset_mask", None)
            if reset_mask is not None:
                episode_starts[tick_index] = reset_mask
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
            bootstrap = discounts * values * step.time_outs.unsqueeze(1).float()
            rollout.term_values[tick_index] = step.term_values + bootstrap
            if raw_term_sum is not None:
                raw_term_sum += step.term_values.sum(dim=0)
            rollout.dones[tick_index] = step.dones
            stats.record(environment, step.dones)
            self.actor_observations = step.actor_observations
            self.critic_observations = step.critic_observations
        if raw_term_sum is not None:
            rollout.mean_raw_term_values = raw_term_sum / rollout.log_probs.numel()
        (
            self._last_speed_diagnostics,
            self._last_curriculum_speed_diagnostics,
            self._last_health_diagnostics,
        ) = stats.finish(rollout)
        if stats.deepak_mk9_sums is not None:
            means = stats.deepak_mk9_sums / rollout.log_probs.numel()
            self._last_deepak_mk9_terms = dict(
                zip(stats.deepak_mk9_names, means.tolist(), strict=True)
            )
        return rollout, parts.critic.values(self.critic_observations)

    def train(
        self,
        iteration_count: int,
        *,
        start: int = 0,
        total: int | None = None,
        schedule_start: int = 0,
    ) -> list[IterationRecord]:
        """Run ``iteration_count`` collect-and-update iterations; return their records."""
        config, actor = self.learner.config, self.learner.parts.actor
        records = []
        total = iteration_count if total is None else total
        if self.start_update is None and iteration_count > 0:
            self.start_update = start
        for iteration_index in range(start, start + iteration_count):
            began = perf_counter()
            training_fraction = iteration_index / max(total - 1, 1)
            assert self.start_update is not None
            update_offset = iteration_index - self.start_update
            warmup_rate = config.actor_warmup_rate_at(update_offset)
            critic_only = update_offset < config.actor_hold_updates or warmup_rate == 0.0
            if warmup_rate is not None:
                self.learner.set_actor_learning_rate(warmup_rate)
            elif update_offset > 0 and config.actor_warmup_rate_at(update_offset - 1) is not None:
                self.learner.set_actor_learning_rate(config.initial_actor_learning_rate)
            actor_rate = 0.0 if critic_only else self.learner.learning_rate
            critic_rate = float(self.learner.optimizer.param_groups[-1]["lr"])
            if not critic_only or config.apply_spread_caps_during_warmup:
                actor.set_spread_caps(*config.spread_caps.caps_at(training_fraction))
            for schedule_hook in self.schedule_hooks:
                schedule_hook(
                    (iteration_index - schedule_start) / max(total - schedule_start - 1, 1)
                )
            rollout, last_values = self.collect()
            losses = self.learner.update(
                rollout,
                last_values,
                entropy_coefficient=config.entropy.coefficient_at(training_fraction),
                critic_only=critic_only,
                adapt_actor_rate=warmup_rate is None,
            )
            mean_terms = rollout.mean_raw_term_values
            if mean_terms is None:
                mean_terms = rollout.term_values.mean(dim=(0, 1))
            action_std = actor.action_std().tolist()
            diagnostics = self._diagnostics(rollout, action_std)
            diagnostics.update(actor_learning_rate=actor_rate, critic_learning_rate=critic_rate)
            records.append(
                IterationRecord(
                    iteration_index,
                    losses,
                    mean_terms.tolist(),
                    action_std,
                    (
                        rollout.environment_metrics.tolist()
                        if rollout.environment_metrics is not None
                        else []
                    ),
                    perf_counter() - began,
                    diagnostics,
                )
            )
        return records

    def _diagnostics(self, rollout: Rollout, action_std: list[float]) -> dict[str, object]:
        assert rollout.finished_episode_count is not None
        assert rollout.finished_episode_ticks is not None
        assert rollout.nonfinite_robot_mask is not None
        episode_count, episode_ticks, nonfinite_count = torch.stack(
            (
                rollout.finished_episode_count,
                rollout.finished_episode_ticks,
                rollout.nonfinite_robot_mask.sum(),
            )
        ).tolist()
        diagnostics: dict[str, object] = {
            **self.learner.last_kl_percentiles,
            "learning_rate": self.learner.learning_rate,
            "minibatch_steps": self.learner.last_minibatch_steps,
            "skipped_nonfinite_steps": self.learner.last_skipped_nonfinite_steps,
            "last_skip_reason": self.learner.last_skip_reason,
            "batch_summary": self.learner.last_batch_summary,
            "term_advantage_share": self.learner.last_term_advantage_share,
            "term_advantage_cosine": self.learner.last_term_advantage_cosine,
            "mean_episode_length_ticks": episode_ticks / episode_count if episode_count else None,
            "nonfinite_robot_count": nonfinite_count,
            "mean_action_std": sum(action_std) / len(action_std),
            **self._last_speed_diagnostics,
            **self._last_health_diagnostics,
        }
        if self._last_deepak_mk9_terms:
            diagnostics["deepak_mk9_terms"] = self._last_deepak_mk9_terms
        if self.learner.config.kl_early_stop_actor_only:
            diagnostics["actor_minibatch_steps"] = self.learner.last_actor_minibatch_steps
        if rollout.curriculum_environment_metrics is not None:
            curr_ep_len = None
            if (
                rollout.curriculum_finished_episode_count is not None
                and rollout.curriculum_finished_episode_ticks is not None
            ):
                curr_count, curr_ticks = torch.stack(
                    (
                        rollout.curriculum_finished_episode_count,
                        rollout.curriculum_finished_episode_ticks,
                    )
                ).tolist()
                curr_ep_len = curr_ticks / curr_count if curr_count else None
            diagnostics["_curriculum_raw"] = {
                "metrics": rollout.curriculum_environment_metrics.tolist(),
                "mean_episode_length_ticks": curr_ep_len,
                "speed": self._last_curriculum_speed_diagnostics,
            }
        multipliers = self.learner.parts.constraint.multipliers()
        if multipliers is not None:
            cost_count = multipliers.numel()
            cost_names = self.environment.term_names[
                len(self.environment.term_names) - cost_count :
            ]
            diagnostics["constraint_multipliers"] = dict(
                zip(cost_names, multipliers.tolist(), strict=True)
            )
        return diagnostics
