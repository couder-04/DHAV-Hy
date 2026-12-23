"""Per-robot copies of a batch-1 stateful teacher, and DAgger on a labelled subset of robots."""

import math
import traceback

import torch
from torch import nn

from deep.s4.actor import TanhGaussian
from deep.s4.distill import DaggerParts, DaggerTrainer
from deep.s4.distill.per_robot_policy import PerRobotPolicy
from deep.s4.distill.policy_state import SwappedPolicy, check_against_copies
from deep.s4.toy import PointMassEnvironment
from tests.s4.test_m2_distill import LinearTeacher, _dagger_config, _student


class CountingTeacher(nn.Module):
    """Batch-1 like the team teachers: reshape to [1, 2] and count its own calls in a buffer."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("calls", torch.zeros(1))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        row = observations.reshape(1, 2)
        self.calls += 1
        return torch.cat((row.sum(1, keepdim=True), self.calls.view(1, 1)), dim=1)


class AttributeStateTeacher(nn.Module):
    """Keeps state in a plain tensor attribute (not a buffer), like dark 494e3252's wrappers."""

    def __init__(self) -> None:
        super().__init__()
        self.total = torch.zeros(1)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        self.total = self.total + observations.sum()
        return self.total.view(1, 1)


class ScalarStateTeacher(nn.Module):
    """Keeps state in a Python int, float, bool and list, like dark 53e0e011's gear logic."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.filtered = 0.0
        self.is_primed = False
        self.history = [0.0, 0.0]

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        value = float(observations.sum())
        self.filtered = value if not self.is_primed else 0.5 * (self.filtered + value)
        self.is_primed = True
        self.history = [self.history[1], value]
        return torch.tensor([[self.calls * self.filtered + self.history[0]]])


class DictStateTeacher(nn.Module):
    """Keeps state in a dict: swapping does not cover it, so the check must refuse it."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: dict[str, int] = {"count": 0}

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        self.calls["count"] = self.calls["count"] + 1
        return observations[:, :1] * self.calls["count"]


def test_swapped_state_covers_tensor_attributes():
    scripted = torch.jit.script(AttributeStateTeacher())
    check_against_copies(scripted, width=2)
    swapped = SwappedPolicy(scripted, robot_count=2)
    swapped.call(0, torch.ones(1, 2))
    second = swapped.call(0, torch.ones(1, 2))
    assert float(second) == 4.0 and float(swapped.call(1, torch.ones(1, 2))) == 2.0


def test_swapped_state_covers_scalar_and_list_attributes():
    scripted = torch.jit.script(ScalarStateTeacher())
    check_against_copies(scripted, width=2)
    swapped = SwappedPolicy(scripted, robot_count=2)
    swapped.call(0, torch.ones(1, 2))
    # Robot 0, second call: calls 2, filtered (2 + 2) / 2 = 2, history[0] = 2 -> 6.
    assert float(swapped.call(0, torch.ones(1, 2))) == 6.0
    # Robot 1 starts fresh: calls 1, filtered 2, history[0] = 0 -> 2.
    assert float(swapped.call(1, torch.ones(1, 2))) == 2.0


def test_check_refuses_state_it_cannot_swap():
    try:
        check_against_copies(torch.jit.script(DictStateTeacher()), width=2)
    except ValueError:
        return
    raise AssertionError("hidden dict state must be refused")


def _policy(robot_count: int) -> PerRobotPolicy:
    # Two workers for three robots: blocks of different sizes in different processes.
    return PerRobotPolicy(
        torch.jit.script(CountingTeacher()),
        robot_count,
        output_width=2,
        input_width=2,
        worker_count=2,
    )


def test_each_robot_has_its_own_state_and_inactive_rows_are_zero():
    policy = _policy(3)
    inputs = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    every = torch.ones(3, dtype=torch.bool)
    policy(inputs, every)
    second = policy(inputs, torch.tensor([True, False, True]))
    # Column 0 is the robot's own input sum; column 1 counts that robot's calls only.
    assert torch.equal(second, torch.tensor([[3.0, 2.0], [0.0, 0.0], [11.0, 2.0]]))
    third = policy(inputs, every)
    assert third[:, 1].tolist() == [3.0, 2.0, 3.0]


def test_reset_gives_a_fresh_copy():
    policy = _policy(2)
    inputs = torch.zeros(2, 2)
    every = torch.ones(2, dtype=torch.bool)
    policy(inputs, every)
    policy(inputs, every)
    policy.reset(torch.tensor([False, True]))
    assert policy(inputs, every)[:, 1].tolist() == [3.0, 1.0]


def test_dagger_labels_only_the_leading_robots():
    torch.manual_seed(0)
    config = _dagger_config(2, 1)
    labelled = type(config)(**{**config.__dict__, "labelled_robot_count": 8})
    trainer = DaggerTrainer(
        PointMassEnvironment(32, 16, seed=1),
        DaggerParts(LinearTeacher(), (0, 1), _student()),
        labelled,
        seed=2,
    )
    trainer.train()
    assert trainer.dataset.round_sample_counts == (8 * 16,) * 2
    observations, labels = trainer.dataset.tensors()
    assert observations.shape == (2 * 8 * 16, 2) and labels.shape == (2 * 8 * 16, 1)


class SometimesNanTeacher(LinearTeacher):
    """The linear teacher, but NaN for robots whose speed column is negative."""

    def forward(self, observations: torch.Tensor) -> TanhGaussian:
        mean = self.layer(observations)
        mean = torch.where(observations[:, :1] < 0, torch.nan, mean)
        return TanhGaussian(mean, torch.full_like(mean, 0.1), torch.ones(1))


def test_dagger_drops_and_counts_nan_teacher_labels():
    torch.manual_seed(0)
    trainer = DaggerTrainer(
        PointMassEnvironment(32, 16, seed=1),
        DaggerParts(SometimesNanTeacher(), (0, 1), _student()),
        _dagger_config(2, 1),
        seed=2,
    )
    records = trainer.train()
    observations, labels = trainer.dataset.tensors()
    assert torch.isfinite(labels).all() and torch.isfinite(observations).all()
    dropped = sum(record.dropped_sample_count for record in records)
    assert dropped > 0 and len(labels) + dropped == 2 * 32 * 16
    assert all(math.isfinite(record.fit_loss) for record in records)


def run():
    results = []
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                check()
                results.append((name, "pass", ""))
            except Exception:
                results.append((name, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    for name, status, note in run():
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
