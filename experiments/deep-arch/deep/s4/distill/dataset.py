"""The DAgger dataset: (student observation, teacher label, weight) rows from every round.

DAgger fits the student on the union of all rounds (Ross et al. 2011). With
``max_sample_count`` None nothing is dropped; D109 Q35 caps it at 2 M samples and keeps the
newest (FIFO: the oldest rows of the oldest rounds go first).
"""

import torch
from torch import Tensor

DAGGER_SAMPLE_CAP = 2_000_000  # D109 Q35: keep the newest 2 M samples


class AggregatedDataset:
    """Rows of student inputs, teacher targets and optional sample weights, grouped by round."""

    def __init__(self, max_sample_count: int | None = None) -> None:
        if max_sample_count is not None and max_sample_count < 1:
            raise ValueError("max_sample_count must be positive or None")
        self.max_sample_count = max_sample_count
        self.round_observations: list[Tensor] = []
        self.round_labels: list[Tensor] = []
        self.round_weights: list[Tensor] = []

    def add_round(
        self,
        student_observations: Tensor,
        teacher_means: Tensor,
        sample_weights: Tensor | None = None,
    ) -> None:
        """Append one round.

        Parameters
        ----------
        student_observations : Tensor
            float32 (sample_count, student_observation_size) student inputs.
        teacher_means : Tensor
            float32 (sample_count, action_count) teacher targets (pre-squash means or
            bounded actions depending on ``loss_space``).
        sample_weights : Tensor or None
            Optional float32 (sample_count,) non-negative per-sample loss weights.
            Defaults to ones when omitted.
        """
        sample_count = student_observations.shape[0]
        if sample_count != teacher_means.shape[0]:
            raise ValueError("one teacher label per student observation")
        if sample_weights is None:
            weights = torch.ones(sample_count, dtype=torch.float32)
        else:
            if sample_weights.ndim != 1 or sample_weights.shape[0] != sample_count:
                raise ValueError("sample_weights must be 1-D with one weight per sample")
            weights = sample_weights.detach().to(dtype=torch.float32, device="cpu")
            if not bool(torch.isfinite(weights).all()) or bool((weights < 0.0).any()):
                raise ValueError("sample_weights must be finite and non-negative")
        self.round_observations.append(student_observations.detach().cpu())
        self.round_labels.append(teacher_means.detach().cpu())
        self.round_weights.append(weights)
        self._drop_oldest()

    def _drop_oldest(self) -> None:
        """Drop the oldest rows until the cap holds (FIFO)."""
        if self.max_sample_count is None:
            return
        excess = sum(self.round_sample_counts) - self.max_sample_count
        while excess > 0:
            oldest_count = self.round_observations[0].shape[0]
            if oldest_count <= excess:
                self.round_observations.pop(0)
                self.round_labels.pop(0)
                self.round_weights.pop(0)
                excess -= oldest_count
            else:
                self.round_observations[0] = self.round_observations[0][excess:]
                self.round_labels[0] = self.round_labels[0][excess:]
                self.round_weights[0] = self.round_weights[0][excess:]
                excess = 0

    @property
    def round_sample_counts(self) -> tuple[int, ...]:
        """Samples contributed by each round, in round order."""
        return tuple(observations.shape[0] for observations in self.round_observations)

    def tensors(self) -> tuple[Tensor, Tensor]:
        """Return (observations, labels) of every round, concatenated in round order."""
        if not self.round_observations:
            raise ValueError("the dataset is empty")
        return torch.cat(self.round_observations), torch.cat(self.round_labels)

    def weighted_tensors(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return (observations, labels, sample_weights) concatenated in round order."""
        if not self.round_observations:
            raise ValueError("the dataset is empty")
        return (
            torch.cat(self.round_observations),
            torch.cat(self.round_labels),
            torch.cat(self.round_weights),
        )


class EpisodeFilterBuffer:
    """Buffer transitions per robot episode and discard any episode with an unsafe tick.

    An episode (or trailing round window) is committed only if it completed with zero falls,
    zero self-contacts, and zero non-finite inputs, labels, or states.
    """

    def __init__(self, robot_count: int) -> None:
        if robot_count <= 0:
            raise ValueError("robot_count must be positive")
        self.robot_count = robot_count
        self._pending_observations: list[list[Tensor]] = [[] for _ in range(robot_count)]
        self._pending_labels: list[list[Tensor]] = [[] for _ in range(robot_count)]
        self._pending_weights: list[list[Tensor]] = [[] for _ in range(robot_count)]
        self._is_dirty = [False] * robot_count
        self._committed_observations: list[Tensor] = []
        self._committed_labels: list[Tensor] = []
        self._committed_weights: list[Tensor] = []
        self.dropped_episode_count = 0
        self.dropped_unsafe_sample_count = 0
        self._observation_width: int | None = None
        self._label_width: int | None = None
        self._observation_dtype: torch.dtype = torch.float32
        self._label_dtype: torch.dtype = torch.float32

    def record_tick(
        self,
        observations: Tensor,
        labels: Tensor,
        weights: Tensor,
        *,
        is_unsafe: Tensor,
        is_done: Tensor,
    ) -> None:
        """Record one tick for every tracked robot and flush finished episodes."""
        if observations.shape[0] != self.robot_count or labels.shape[0] != self.robot_count:
            raise ValueError("tick batch size must match robot_count")
        self._observation_width = observations.shape[1]
        self._label_width = labels.shape[1]
        self._observation_dtype = observations.dtype
        self._label_dtype = labels.dtype

        obs_cpu = observations.detach().cpu()
        labels_cpu = labels.detach().cpu()
        weights_cpu = weights.detach().to(dtype=torch.float32, device="cpu")
        unsafe_flags = is_unsafe.detach().cpu().tolist()
        done_flags = is_done.detach().cpu().tolist()

        for robot_index in range(self.robot_count):
            if unsafe_flags[robot_index]:
                if not self._is_dirty[robot_index]:
                    self.dropped_unsafe_sample_count += len(self._pending_observations[robot_index])
                    self._clear_pending(robot_index)
                    self._is_dirty[robot_index] = True
                self.dropped_unsafe_sample_count += 1
            elif self._is_dirty[robot_index]:
                self.dropped_unsafe_sample_count += 1
            else:
                self._pending_observations[robot_index].append(obs_cpu[robot_index])
                self._pending_labels[robot_index].append(labels_cpu[robot_index])
                self._pending_weights[robot_index].append(weights_cpu[robot_index])

            if done_flags[robot_index]:
                self._finish_episode(robot_index)

    def _clear_pending(self, robot_index: int) -> None:
        self._pending_observations[robot_index].clear()
        self._pending_labels[robot_index].clear()
        self._pending_weights[robot_index].clear()

    def _finish_episode(self, robot_index: int) -> None:
        if self._is_dirty[robot_index]:
            self.dropped_episode_count += 1
            self._clear_pending(robot_index)
            self._is_dirty[robot_index] = False
            return
        if self._pending_observations[robot_index]:
            self._committed_observations.append(
                torch.stack(self._pending_observations[robot_index])
            )
            self._committed_labels.append(torch.stack(self._pending_labels[robot_index]))
            self._committed_weights.append(torch.stack(self._pending_weights[robot_index]))
            self._clear_pending(robot_index)

    def flush(self) -> tuple[Tensor, Tensor, Tensor]:
        """Commit clean open windows, drop tainted ones, and return concatenated tensors."""
        for robot_index in range(self.robot_count):
            self._finish_episode(robot_index)
        if not self._committed_observations:
            obs_width = 0 if self._observation_width is None else self._observation_width
            label_width = 0 if self._label_width is None else self._label_width
            return (
                torch.empty((0, obs_width), dtype=self._observation_dtype),
                torch.empty((0, label_width), dtype=self._label_dtype),
                torch.empty((0,), dtype=torch.float32),
            )
        observations = torch.cat(self._committed_observations, dim=0)
        labels = torch.cat(self._committed_labels, dim=0)
        weights = torch.cat(self._committed_weights, dim=0)
        self._committed_observations.clear()
        self._committed_labels.clear()
        self._committed_weights.clear()
        return observations, labels, weights
