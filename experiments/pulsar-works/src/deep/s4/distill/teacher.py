"""The privileged teacher of arm 4-3: B0's PPO actor reading privileged inputs (D97, D62 C).

The teacher is trained exactly like B0 (same rewards, costs, critic, PPO), only its actor
reads columns of the critic input instead of the E0 actor input. `PrivilegedTeacherEnvironment`
wraps any `TrainingEnvironment` so the unchanged PPO runner trains it.

Which columns the teacher reads is config (`TeacherInput`): the whole critic input (S1, S2,
S3, privileged state, world), or S1 plus truth only (S1 frame, privileged state, world;
the S2 belief and S3 contract dropped, as "S1 + truth" on the brief).
"""

from dataclasses import dataclass, replace
from typing import Literal

import torch
from torch import Tensor

from deep.s4.observations.layout import ActorObservationLayout
from deep.s4.ppo.environment import EnvironmentStep, TrainingEnvironment
from deep.s4.wiring import RobotLearnerSpec

TeacherColumns = Literal["critic", "s1_and_truth"]


@dataclass(frozen=True, kw_only=True)
class TeacherInput:
    """Which critic-input columns the teacher reads. Required: the arm states it."""

    columns: TeacherColumns


def teacher_columns(
    teacher_input: TeacherInput, actor_layout: ActorObservationLayout, critic_size: int
) -> tuple[int, ...]:
    """Return the critic-input columns the teacher reads, in critic order."""
    if teacher_input.columns == "critic":
        return tuple(range(critic_size))
    if teacher_input.columns == "s1_and_truth":
        frame = actor_layout.block_slices["s1_frame"]
        return (*range(frame.start, frame.stop), *range(actor_layout.size, critic_size))
    raise ValueError(f"unknown teacher columns {teacher_input.columns!r}")


def privileged_teacher_spec(spec: RobotLearnerSpec, teacher_input_size: int) -> RobotLearnerSpec:
    """Return B0's learner spec with the actor widened to the teacher's input."""
    return replace(spec, actor_observation_size=teacher_input_size)


class PrivilegedTeacherEnvironment:
    """A `TrainingEnvironment` whose actor inputs are selected critic-input columns."""

    def __init__(
        self, environment: TrainingEnvironment, columns: tuple[int, ...], *, device: str = "cpu"
    ) -> None:
        self.environment = environment
        self.columns = torch.tensor(columns, dtype=torch.int64, device=device)
        self.term_names = environment.term_names
        self.reward_term_count = environment.reward_term_count
        self.actor_observation_size = len(columns)
        self.critic_observation_size = environment.critic_observation_size

    @property
    def last_reset_mask(self) -> Tensor | None:
        """Return the underlying environment's (num_envs,) episode-start mask."""
        return getattr(self.environment, "last_reset_mask", None)

    @property
    def last_nonfinite_mask(self) -> Tensor | None:
        """Return the wrapped environment's latest non-finite guard mask, if present."""
        return getattr(self.environment, "last_nonfinite_mask", None)

    @property
    def last_metrics(self) -> Tensor | None:
        """Return the underlying environment's latest tick counters."""
        return getattr(self.environment, "last_metrics", None)

    @property
    def last_deepak_mk9_terms(self) -> tuple[tuple[str, ...], Tensor] | None:
        """Return the underlying environment's named MK9 contribution sums."""
        return getattr(self.environment, "last_deepak_mk9_terms", None)

    def _teacher_inputs(self, critic_observations: Tensor) -> Tensor:
        return critic_observations.index_select(1, self.columns.to(critic_observations.device))

    def reset(self) -> tuple[Tensor, Tensor]:
        """Reset; return (teacher inputs, critic inputs)."""
        _, critic_observations = self.environment.reset()
        self.critic_observation_size = self.environment.critic_observation_size
        return self._teacher_inputs(critic_observations), critic_observations

    def step(self, actions: Tensor, action_std: Tensor) -> EnvironmentStep:
        """Step the wrapped environment and swap in the teacher's inputs."""
        step = self.environment.step(actions, action_std)
        return replace(step, actor_observations=self._teacher_inputs(step.critic_observations))
