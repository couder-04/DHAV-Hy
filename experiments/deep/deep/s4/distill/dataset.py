"""The DAgger dataset: (student observation, teacher label) pairs from every round, all kept.

DAgger fits the student on the union of all rounds (Ross et al. 2011), so nothing is dropped.
At robot scale this grows by env_count x ticks_per_round rows per round; the job must size
``ticks_per_round`` to the memory it has.
"""

import torch
from torch import Tensor


class AggregatedDataset:
    """Rows of student inputs and teacher pre-squash means, grouped by round."""

    def __init__(self) -> None:
        self.round_observations: list[Tensor] = []
        self.round_labels: list[Tensor] = []

    def add_round(self, student_observations: Tensor, teacher_means: Tensor) -> None:
        """Append one round.

        Parameters
        ----------
        student_observations : Tensor
            float32 (sample_count, student_observation_size) student inputs.
        teacher_means : Tensor
            float32 (sample_count, action_count) teacher pre-squash means mu*.
        """
        if student_observations.shape[0] != teacher_means.shape[0]:
            raise ValueError("one teacher label per student observation")
        self.round_observations.append(student_observations.detach().cpu())
        self.round_labels.append(teacher_means.detach().cpu())

    @property
    def round_sample_counts(self) -> tuple[int, ...]:
        """Samples contributed by each round, in round order."""
        return tuple(observations.shape[0] for observations in self.round_observations)

    def tensors(self) -> tuple[Tensor, Tensor]:
        """Return (observations, labels) of every round, concatenated in round order."""
        if not self.round_observations:
            raise ValueError("the dataset is empty")
        return torch.cat(self.round_observations), torch.cat(self.round_labels)
