"""DAgger from privileged or specialist teachers into the S4 student (D97 arm 4-3).

Round r runs a beta_r-mixed policy (switched per tick, per burst, or per episode), labels
visited states with the teacher, optionally filters unsafe episodes (falls, self-contacts,
non-finite ticks), aggregates into the dataset, and fits the student with optional action-space
MSE/Huber loss, per-joint/per-sample weights, mirror augmentation, and symmetry regularization.
"""

import math
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional

from deep.s1.frame_layout import FRAME_SIZE
from deep.s4.actor.distribution import TanhGaussian
from deep.s4.actor.network import SquashedGaussianActor
from deep.s4.distill.config import DaggerConfig
from deep.s4.distill.dataset import AggregatedDataset, EpisodeFilterBuffer
from deep.s4.env.config import (
    HIP_ACTION_SCALE_RAD,
    THIGH_CALF_ACTION_SCALE_RAD,
    WHEEL_ACTION_SCALE_RAD_S,
)
from deep.s4.export.guards import DEFAULT_JOINT_POSITIONS_RAD, planar_fk_clearance_loss
from deep.s4.mirror_table import action_entries, actor_entries, build_table, frame_entries
from deep.s4.ppo.environment import EnvironmentStep, TrainingEnvironment
from deep.s4.ppo.mirror import MirrorTable, MirrorTables


@dataclass(frozen=True)
class DaggerParts:
    """Teacher, the critic-input columns it reads, and the student being trained."""

    teacher: nn.Module
    teacher_columns: tuple[int, ...]
    student: SquashedGaussianActor
    sample_weight_fn: Callable[[Tensor, Tensor], Tensor] | None = None
    mirror_tables: tuple[MirrorTable, MirrorTable] | MirrorTables | None = None


@dataclass(frozen=True)
class DaggerRoundRecord:
    """One round: its beta, the samples it added, and the mean fit loss of its last epoch."""

    round_index: int
    beta: float
    added_sample_count: int
    fit_loss: float
    dropped_sample_count: int = 0  # labels with NaN / inf (a teacher can emit NaN actions)
    dropped_input_count: int = 0  # finite labels whose student inputs held NaN / inf
    dropped_episode_count: int = 0  # episodes discarded by strict unsafe-episode filtering
    dropped_unsafe_sample_count: int = 0  # ticks discarded inside unsafe episodes


def _resolve_mirror_tables(
    parts: DaggerParts, observation_width: int
) -> tuple[MirrorTable, MirrorTable]:
    """Return (observation_mirror, action_mirror) for DAgger mirror augmentation / symmetry."""
    provided = parts.mirror_tables
    if isinstance(provided, MirrorTables):
        return provided.actor_observations, provided.actions
    if provided is not None:
        return provided
    action_count = int(parts.student.action_bounds.numel())
    if action_count != 16:
        raise ValueError(
            "default DAgger mirror tables require 16 actions; pass DaggerParts.mirror_tables"
        )
    action_table = build_table(action_entries())
    actor_table_entries = actor_entries()
    if observation_width == len(actor_table_entries):
        return build_table(actor_table_entries), action_table
    if observation_width == FRAME_SIZE:
        return build_table(frame_entries()), action_table
    raise ValueError(
        f"no default mirror table for observation width {observation_width}; "
        "pass DaggerParts.mirror_tables"
    )


class DaggerTrainer:
    """Run DAgger rounds on one training environment."""

    def __init__(
        self,
        environment: TrainingEnvironment,
        parts: DaggerParts,
        config: DaggerConfig,
        *,
        seed: int,
    ) -> None:
        self.environment, self.parts, self.config = environment, parts, config
        self.parts.teacher.eval()
        for parameter in self.parts.teacher.parameters():
            parameter.requires_grad_(False)
        self.dataset = AggregatedDataset(config.max_sample_count)
        self.generator = torch.Generator().manual_seed(seed)
        device = parts.student.action_bounds.device
        self.rollout_generator = (
            self.generator
            if device.type == "cpu"
            else torch.Generator(device=device).manual_seed(seed)
        )
        self.columns = torch.tensor(parts.teacher_columns, device=device, dtype=torch.long)
        self.external_means = getattr(parts.teacher, "dagger_means", None)
        self.external_actions = getattr(parts.teacher, "dagger_actions", None)
        self.checked_bounds = False
        self.dropped_sample_count = self.dropped_input_count = 0
        self.dropped_episode_count = self.dropped_unsafe_sample_count = 0
        self._last_round_weights: Tensor | None = None
        self.joint_weights: Tensor | None = None
        if config.joint_weights is not None:
            action_count = int(parts.student.action_bounds.numel())
            if len(config.joint_weights) != action_count:
                raise ValueError(f"joint_weights length must match action count ({action_count})")
            self.joint_weights = torch.tensor(
                config.joint_weights,
                device=device,
                dtype=parts.student.action_bounds.dtype,
            )
        self.optimizer = torch.optim.Adam(parts.student.parameters(), lr=config.learning_rate)
        self.actor_observations, self.critic_observations = environment.reset()
        self.obs_mirror: MirrorTable | None = None
        self.action_mirror: MirrorTable | None = None
        if config.use_mirror_augmentation or config.symmetry_loss_weight > 0.0:
            self.obs_mirror, self.action_mirror = _resolve_mirror_tables(
                parts, int(self.actor_observations.shape[1])
            )
        self.fk_default_pos: Tensor | None = None
        self.fk_action_scales: Tensor | None = None
        if config.fk_clearance_loss_weight > 0.0:
            dtype = parts.student.action_bounds.dtype
            self.fk_default_pos = torch.tensor(
                DEFAULT_JOINT_POSITIONS_RAD, dtype=dtype, device=device
            )
            leg_block = (
                HIP_ACTION_SCALE_RAD,
                THIGH_CALF_ACTION_SCALE_RAD,
                THIGH_CALF_ACTION_SCALE_RAD,
                WHEEL_ACTION_SCALE_RAD_S,
            )
            self.fk_action_scales = torch.tensor(leg_block * 4, dtype=dtype, device=device)

    def _uses_action_space(self) -> bool:
        return self.config.loss_space in ("action_mse", "action_huber")

    def _teacher_targets(self, actor_observations: Tensor, critic_observations: Tensor) -> Tensor:
        labelled = self.labelled_count()
        if self._uses_action_space():
            if self.external_actions is not None:
                return self.external_actions(actor_observations[:labelled])
            if self.external_means is not None:
                means = self.external_means(actor_observations[:labelled])
                return self.parts.student.action_bounds * torch.tanh(means)
        elif self.external_means is not None:
            return self.external_means(actor_observations[:labelled])
        critic_rows = critic_observations[:labelled]
        distribution = self.parts.teacher(critic_rows.index_select(1, self.columns))
        if not self.checked_bounds:
            if not torch.equal(
                distribution.action_bounds.to(self.parts.student.action_bounds),
                self.parts.student.action_bounds,
            ):
                raise ValueError("DAgger teacher and student must have equal action bounds")
            self.checked_bounds = True
        if self._uses_action_space():
            return distribution.deterministic_actions()
        return distribution.mean

    def deterministic_teacher_actions(
        self, actor_observations: Tensor, critic_observations: Tensor
    ) -> Tensor:
        """Return bounded teacher actions for the leading labelled robots."""
        targets = self._teacher_targets(actor_observations, critic_observations)
        if self._uses_action_space():
            return targets
        return self.parts.student.action_bounds * torch.tanh(targets)

    def _sample_weights(self, labelled: int, device: torch.device) -> Tensor:
        if self.parts.sample_weight_fn is None:
            return torch.ones(labelled, dtype=torch.float32, device=device)
        weights = self.parts.sample_weight_fn(
            self.actor_observations[:labelled], self.critic_observations[:labelled]
        )
        return weights.detach().to(dtype=torch.float32, device=device)

    def _unsafe_tick_mask(
        self, step: EnvironmentStep, labelled: int, is_finite_io: Tensor
    ) -> Tensor:
        device = is_finite_io.device
        terminated = step.dones[:labelled].to(device) & ~step.time_outs[:labelled].to(device)
        obs_finite = torch.isfinite(step.actor_observations[:labelled]).all(dim=1).to(device)
        terms_finite = torch.isfinite(step.term_values[:labelled]).all(dim=1).to(device)
        unsafe = terminated | ~is_finite_io | ~obs_finite | ~terms_finite

        for attr_name in (
            "last_nonfinite_mask",
            "last_fall_mask",
            "last_self_contact_mask",
            "last_unsafe_mask",
        ):
            mask = getattr(self.environment, attr_name, None)
            if isinstance(mask, Tensor):
                unsafe = unsafe | mask[:labelled].to(device=device, dtype=torch.bool)

        term_names = getattr(self.environment, "term_names", ())
        for unsafe_term in ("C1_fall", "self_contact"):
            if unsafe_term in term_names:
                column = term_names.index(unsafe_term)
                unsafe = unsafe | (step.term_values[:labelled, column].to(device) > 0.0)

        backend = getattr(getattr(self.environment, "parts", None), "backend", None)
        reading = getattr(backend, "reading", None)
        sc_counts = getattr(reading, "self_contact_counts", None)
        if isinstance(sc_counts, Tensor):
            unsafe = unsafe | (sc_counts[:labelled].to(device) > 0)
        return unsafe

    def _select_executed_actions(
        self,
        teacher_targets: Tensor,
        student_distribution: TanhGaussian,
        drives: Tensor,
        labelled: int,
    ) -> Tensor:
        if self._uses_action_space():
            actions = student_distribution.deterministic_actions().clone()
            actions[:labelled] = torch.where(
                drives.unsqueeze(1), teacher_targets, actions[:labelled]
            )
            return actions
        executed_means = student_distribution.mean.clone()
        executed_means[:labelled] = torch.where(
            drives.unsqueeze(1), teacher_targets, executed_means[:labelled]
        )
        return student_distribution.squash(executed_means)

    def _update_mixing_state(
        self,
        uses_teacher: Tensor | None,
        burst_remaining: Tensor | None,
        ended: Tensor,
        beta: float,
    ) -> tuple[Tensor | None, Tensor | None]:
        mode = self.config.mixing_mode
        if mode == "tick":
            return uses_teacher, burst_remaining
        assert uses_teacher is not None
        if mode == "episode":
            needs_draw = ended
        else:
            assert burst_remaining is not None
            burst_remaining = burst_remaining - 1
            needs_draw = ended | (burst_remaining <= 0)
        if bool(needs_draw.any()):
            redrawn = (
                torch.rand(ended.shape[0], generator=self.rollout_generator, device=ended.device)
                < beta
            )
            uses_teacher = torch.where(needs_draw, redrawn, uses_teacher)
            if burst_remaining is not None:
                burst_remaining = torch.where(
                    needs_draw,
                    torch.full_like(burst_remaining, self.config.burst_ticks),
                    burst_remaining,
                )
        return uses_teacher, burst_remaining

    @torch.no_grad()
    def collect_weighted_round(self, beta: float) -> tuple[Tensor, Tensor, Tensor]:
        """Run the beta-mixed policy; return (student inputs, teacher targets, sample weights)."""
        student = self.parts.student
        cap = self.config.max_sample_count
        labelled = self.labelled_count()
        device = student.action_bounds.device
        mixing_mode = self.config.mixing_mode

        uses_teacher = (
            torch.rand(labelled, generator=self.rollout_generator, device=device) < beta
            if mixing_mode in ("burst", "episode")
            else None
        )
        burst_remaining = (
            torch.full((labelled,), self.config.burst_ticks, dtype=torch.int64, device=device)
            if mixing_mode == "burst"
            else None
        )
        episode_buffer = (
            EpisodeFilterBuffer(labelled) if self.config.filter_unsafe_episodes else None
        )
        kept_ticks = (
            min(self.config.ticks_per_round, (cap + labelled - 1) // labelled + 1) if cap else None
        )
        obs_rows: deque[Tensor] = deque(maxlen=kept_ticks)
        label_rows: deque[Tensor] = deque(maxlen=kept_ticks)
        weight_rows: deque[Tensor] = deque(maxlen=kept_ticks)

        for _ in range(self.config.ticks_per_round):
            teacher_targets = self._teacher_targets(
                self.actor_observations, self.critic_observations
            )
            student_distribution = student(self.actor_observations)
            weights = self._sample_weights(labelled, teacher_targets.device)

            label_finite = torch.isfinite(teacher_targets).all(dim=1)
            self.dropped_sample_count += int((~label_finite).sum())
            input_finite = torch.isfinite(self.actor_observations[:labelled]).all(dim=1)
            self.dropped_input_count += int((label_finite & ~input_finite).sum())
            is_finite = label_finite & input_finite

            step_uses_teacher = (
                torch.rand(
                    labelled, generator=self.rollout_generator, device=teacher_targets.device
                )
                < beta
                if mixing_mode == "tick"
                else uses_teacher
            )
            assert step_uses_teacher is not None
            actions = self._select_executed_actions(
                teacher_targets, student_distribution, step_uses_teacher & label_finite, labelled
            )
            tick_obs = self.actor_observations[:labelled].clone()
            step = self.environment.step(actions, student.action_std().expand_as(actions))
            self.actor_observations = step.actor_observations
            self.critic_observations = step.critic_observations

            if episode_buffer is not None:
                is_unsafe = self._unsafe_tick_mask(step, labelled, is_finite)
                episode_buffer.record_tick(
                    tick_obs,
                    teacher_targets,
                    weights,
                    is_unsafe=is_unsafe,
                    is_done=step.dones[:labelled],
                )
            else:
                obs_rows.append(tick_obs[is_finite])
                label_rows.append(teacher_targets[is_finite])
                weight_rows.append(weights[is_finite])

            uses_teacher, burst_remaining = self._update_mixing_state(
                uses_teacher, burst_remaining, step.dones[:labelled].to(device), beta
            )

        if episode_buffer is not None:
            observations, labels, sample_weights = episode_buffer.flush()
            self.dropped_episode_count += episode_buffer.dropped_episode_count
            self.dropped_unsafe_sample_count += episode_buffer.dropped_unsafe_sample_count
        else:
            observations = torch.cat(tuple(obs_rows))
            labels = torch.cat(tuple(label_rows))
            sample_weights = torch.cat(tuple(weight_rows))
        if cap:
            observations, labels, sample_weights = (
                observations[-cap:],
                labels[-cap:],
                sample_weights[-cap:],
            )
        self._last_round_weights = sample_weights
        return observations, labels, sample_weights

    @torch.no_grad()
    def collect_round(self, beta: float) -> tuple[Tensor, Tensor]:
        """Run the beta-mixed policy; return (student inputs, teacher targets) of every tick."""
        observations, labels, _ = self.collect_weighted_round(beta)
        return observations, labels

    def labelled_count(self) -> int:
        """Return how many leading robots are labelled (all when the config names none)."""
        env_count = self.actor_observations.shape[0]
        count = self.config.labelled_robot_count
        return env_count if count is None else min(count, env_count)

    def _predict_in_loss_space(self, observations: Tensor) -> Tensor:
        distribution = self.parts.student(observations)
        if self._uses_action_space():
            return distribution.deterministic_actions()
        return distribution.mean

    def _minibatch_loss(
        self, batch_obs: Tensor, batch_targets: Tensor, batch_weights: Tensor, *, has_weights: bool
    ) -> Tensor:
        use_mirror = self.config.use_mirror_augmentation
        sym_weight = self.config.symmetry_loss_weight
        if use_mirror:
            assert self.obs_mirror is not None and self.action_mirror is not None
            mirrored_obs = self.obs_mirror.apply(batch_obs)
            mirrored_targets = self.action_mirror.apply(batch_targets)
            fit_obs = torch.cat((batch_obs, mirrored_obs), dim=0)
            fit_targets = torch.cat((batch_targets, mirrored_targets), dim=0)
            fit_weights = torch.cat((batch_weights, batch_weights), dim=0)
            predictions = self._predict_in_loss_space(fit_obs)
        else:
            fit_targets = batch_targets
            fit_weights = batch_weights
            predictions = self._predict_in_loss_space(batch_obs)

        if self.config.loss_space == "action_huber":
            element_loss = functional.huber_loss(
                predictions, fit_targets, reduction="none", delta=self.config.huber_delta
            )
        else:
            element_loss = (predictions - fit_targets).square()

        if self.joint_weights is not None:
            per_sample = (element_loss * self.joint_weights.to(element_loss)).mean(dim=1)
        else:
            per_sample = element_loss.mean(dim=1)

        if has_weights:
            weights_t = fit_weights.to(per_sample)
            loss = (per_sample * weights_t).sum() / weights_t.sum().clamp_min(1e-8)
        else:
            loss = per_sample.mean()

        if sym_weight > 0.0:
            assert self.obs_mirror is not None and self.action_mirror is not None
            if use_mirror:
                pred_orig, pred_mirrored = predictions.chunk(2, dim=0)
            else:
                pred_orig = predictions
                pred_mirrored = self._predict_in_loss_space(self.obs_mirror.apply(batch_obs))
            sym_loss = (pred_orig - self.action_mirror.apply(pred_mirrored)).square().mean()
            loss = loss + sym_weight * sym_loss
        if self.config.fk_clearance_loss_weight > 0.0 and self._uses_action_space():
            assert self.fk_default_pos is not None and self.fk_action_scales is not None
            fk_loss = planar_fk_clearance_loss(
                predictions,
                self.fk_default_pos,
                self.fk_action_scales,
                self.config.fk_clearance_target_m,
            )
            loss = loss + self.config.fk_clearance_loss_weight * fk_loss
        return loss

    def fit(self) -> float:
        """Fit the student on the whole dataset; return the mean loss of the last epoch."""
        if self.dataset.round_observations and sum(self.dataset.round_sample_counts) == 0:
            return 0.0
        observations, labels, sample_weights = self.dataset.weighted_tensors()
        sample_count = observations.shape[0]
        bounds = self.parts.student.action_bounds
        has_weights = bool((sample_weights != 1.0).any())
        epoch_loss = 0.0
        for _ in range(self.config.epochs_per_round):
            order = torch.randperm(sample_count, generator=self.generator)
            batch_losses = []
            for indices in order.split(self.config.minibatch_size):
                batch_obs = observations[indices].to(bounds)
                batch_targets = labels[indices].to(bounds)
                batch_weights = sample_weights[indices].to(bounds)
                loss = self._minibatch_loss(
                    batch_obs, batch_targets, batch_weights, has_weights=has_weights
                )
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                batch_losses.append(float(loss.detach()))
            epoch_loss = sum(batch_losses) / len(batch_losses)
        return epoch_loss

    def train(self) -> list[DaggerRoundRecord]:
        """Run every round; return one record per round."""
        return list(self.train_rounds())

    def train_rounds(self) -> Iterator[DaggerRoundRecord]:
        """Run every round, yielding each record as soon as its fit ends (live logging)."""
        for round_index in range(self.config.round_count):
            beta = self.config.beta.beta_at(round_index)
            self.dropped_sample_count = self.dropped_input_count = 0
            self.dropped_episode_count = self.dropped_unsafe_sample_count = 0
            observations, labels, sample_weights = self.collect_weighted_round(beta)
            self.dataset.add_round(observations, labels, sample_weights)
            fit_loss = self.fit()
            if not math.isfinite(fit_loss):
                raise FloatingPointError(f"DAgger round {round_index} fit loss is {fit_loss}")
            yield DaggerRoundRecord(
                round_index,
                beta,
                len(observations),
                fit_loss,
                self.dropped_sample_count,
                self.dropped_input_count,
                self.dropped_episode_count,
                self.dropped_unsafe_sample_count,
            )
