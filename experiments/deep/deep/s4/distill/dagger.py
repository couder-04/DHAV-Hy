"""DAgger from the privileged teacher into the E0 student (D97 arm 4-3; Ross et al. 2011).

Round r: run the beta_r-mixed policy (each environment and tick executes the teacher's action
with probability beta_r, else the student's), label every visited state with the teacher,
add the round to the aggregated dataset, and fit the student on all rounds.

Loss: MSE between the student's and the teacher's pre-squash means, L = mean (mu_s - mu*)^2.
Why the pre-squash mean and not the actions a = B tanh(mu): (1) the exported action is
B tanh(mu), so equal mu gives equal exported actions; (2) the gradient of an action-space
MSE carries the factor B (1 - tanh^2 mu), which vanishes where the teacher saturates, so
those states would teach nothing; (3) z is dimensionless, so wheels (B = 9) and legs share one
scale without per-group weights; (4) mu is exactly what PPO fine-tuning then starts from.
The student's spread is not distilled: PPO fine-tuning sets it under the G21 caps.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from deep.s4.actor.network import SquashedGaussianActor
from deep.s4.distill.config import DaggerConfig
from deep.s4.distill.dataset import AggregatedDataset
from deep.s4.ppo.environment import TrainingEnvironment


@dataclass(frozen=True)
class DaggerParts:
    """Teacher, the critic-input columns it reads, and the student being trained."""

    teacher: nn.Module
    teacher_columns: tuple[int, ...]
    student: SquashedGaussianActor


@dataclass(frozen=True)
class DaggerRoundRecord:
    """One round: its beta, the samples it added, and the mean fit loss of its last epoch."""

    round_index: int
    beta: float
    added_sample_count: int
    fit_loss: float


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
        self.dataset = AggregatedDataset()
        self.generator = torch.Generator().manual_seed(seed)
        self.optimizer = torch.optim.Adam(parts.student.parameters(), lr=config.learning_rate)
        self.actor_observations, self.critic_observations = environment.reset()

    def _teacher_means(self, critic_observations: Tensor) -> Tensor:
        columns = torch.tensor(self.parts.teacher_columns, device=critic_observations.device)
        return self.parts.teacher(critic_observations.index_select(1, columns)).mean

    @torch.no_grad()
    def collect_round(self, beta: float) -> tuple[Tensor, Tensor]:
        """Run the beta-mixed policy; return (student inputs, teacher means) of every tick."""
        student = self.parts.student
        observation_rows, label_rows = [], []
        for _ in range(self.config.ticks_per_round):
            teacher_means = self._teacher_means(self.critic_observations)
            student_distribution = student(self.actor_observations)
            observation_rows.append(self.actor_observations.clone())
            label_rows.append(teacher_means)
            env_count = teacher_means.shape[0]
            uses_teacher = torch.rand(env_count, generator=self.generator) < beta
            executed_means = torch.where(
                uses_teacher.to(teacher_means.device).unsqueeze(1),
                teacher_means,
                student_distribution.mean,
            )
            actions = student_distribution.squash(executed_means)
            step = self.environment.step(actions, student.action_std().expand_as(actions))
            self.actor_observations = step.actor_observations
            self.critic_observations = step.critic_observations
        return torch.cat(observation_rows), torch.cat(label_rows)

    def fit(self) -> float:
        """Fit the student on the whole dataset; return the mean loss of the last epoch."""
        observations, labels = self.dataset.tensors()
        sample_count = observations.shape[0]
        epoch_loss = 0.0
        for _ in range(self.config.epochs_per_round):
            order = torch.randperm(sample_count, generator=self.generator)
            batch_losses = []
            for indices in order.split(self.config.minibatch_size):
                student_means = self.parts.student(observations[indices]).mean
                loss = (student_means - labels[indices]).square().mean()
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                batch_losses.append(float(loss.detach()))
            epoch_loss = sum(batch_losses) / len(batch_losses)
        return epoch_loss

    def train(self) -> list[DaggerRoundRecord]:
        """Run every round; return one record per round."""
        records = []
        for round_index in range(self.config.round_count):
            beta = self.config.beta.beta_at(round_index)
            observations, labels = self.collect_round(beta)
            self.dataset.add_round(observations, labels)
            records.append(DaggerRoundRecord(round_index, beta, len(observations), self.fit()))
        return records
