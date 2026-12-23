"""M2.2 checks: beta schedule, DAgger on the toy point mass, teacher inputs, export guard."""

import traceback
from pathlib import Path

import torch
from torch import nn

from deep.s4.actor import ActionLayout, ActorConfig, SquashedGaussianActor, TanhGaussian
from deep.s4.auxiliary import AuxiliaryConfig, AuxiliaryHeads, AuxiliaryTarget
from deep.s4.distill import (
    BetaSchedule,
    DaggerConfig,
    DaggerParts,
    DaggerTrainer,
    PrivilegedTeacherEnvironment,
    ShimmedTeacher,
    TeacherInput,
    TrainingOnlyExportError,
    script_for_export,
    teacher_columns,
)
from deep.s4.observations.layout import ActorObservationLayout
from deep.s4.ppo import LearnerParts, PpoLearner, PpoRunner
from deep.s4.toy import TOY_TERM_NAMES, PointMassEnvironment, ToyRunSize, build_toy_runner
from deep.s4.toy.setup import toy_ppo_config

# Teacher z = 1.5 (target - speed): reads critic columns 0 (speed) and 1 (target).
TEACHER_WEIGHTS = (-1.5, 1.5)


class LinearTeacher(nn.Module):
    """A fixed linear teacher on (speed, target), bound 1, as a tanh Gaussian."""

    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.layer.weight.copy_(torch.tensor([TEACHER_WEIGHTS]))

    def forward(self, observations: torch.Tensor) -> TanhGaussian:
        mean = self.layer(observations)
        return TanhGaussian(mean, torch.full_like(mean, 0.1), torch.ones(1))


def _student() -> SquashedGaussianActor:
    return SquashedGaussianActor(
        2,
        ActionLayout(action_bounds=(1.0,), is_wheel=(False,)),
        ActorConfig(initial_action_std=0.3, action_std_floor=0.02, hidden_sizes=(32, 32)),
    )


def _dagger_config(round_count: int, epochs_per_round: int) -> DaggerConfig:
    return DaggerConfig(
        round_count=round_count,
        ticks_per_round=16,
        epochs_per_round=epochs_per_round,
        minibatch_size=128,
        learning_rate=3e-3,
        beta=BetaSchedule(start_beta=1.0, decay_per_round=0.3, floor_beta=0.15),
    )


def test_beta_schedule_values():
    schedule = BetaSchedule(start_beta=1.0, decay_per_round=0.3, floor_beta=0.15)
    betas = [schedule.beta_at(round_index) for round_index in range(5)]
    for got, expected in zip(betas, (1.0, 0.7, 0.4, 0.15, 0.15), strict=True):
        assert abs(got - expected) < 1e-12, betas


def test_teacher_and_student_must_share_action_bounds():
    student = _student()
    student.action_bounds.fill_(2.0)
    trainer = DaggerTrainer(
        PointMassEnvironment(2, 8, seed=0),
        DaggerParts(LinearTeacher(), (0, 1), student),
        _dagger_config(1, 1),
        seed=0,
    )
    try:
        trainer.collect_round(1.0)
    except ValueError as error:
        assert "equal action bounds" in str(error)
    else:
        raise AssertionError("teacher incompatible with student bounds was accepted")


def test_fit_converts_cpu_dataset_to_student_tensor_type():
    student = _student().double()
    trainer = DaggerTrainer(
        PointMassEnvironment(2, 8, seed=0),
        DaggerParts(LinearTeacher(), (0, 1), student),
        _dagger_config(1, 1),
        seed=0,
    )
    trainer.dataset.add_round(torch.zeros(2, 2), torch.ones(2, 1))
    assert trainer.fit() > 0
    assert trainer.dataset.tensors()[0].dtype == torch.float32


def test_student_learns_linear_teacher_and_rounds_aggregate():
    torch.manual_seed(0)
    environment = PointMassEnvironment(32, 16, seed=1)
    student = _student()
    trainer = DaggerTrainer(
        environment, DaggerParts(LinearTeacher(), (0, 1), student), _dagger_config(4, 15), seed=2
    )
    records = trainer.train()
    assert trainer.dataset.round_sample_counts == (32 * 16,) * 4
    observations, labels = trainer.dataset.tensors()
    assert observations.shape == (4 * 32 * 16, 2) and labels.shape == (4 * 32 * 16, 1)
    for record, expected in zip(records, (1.0, 0.7, 0.4, 0.15), strict=True):
        assert abs(record.beta - expected) < 1e-12
    # Held-out states: the student's mean matches the teacher's (z units, MSE).
    probe = torch.rand(256, 2) * 2.0 - 1.0
    with torch.no_grad():
        error = (student(probe).mean - LinearTeacher()(probe).mean).square().mean()
    assert records[-1].fit_loss < 0.01 and float(error) < 0.02, (records[-1], float(error))


def test_ppo_fine_tune_starts_from_student_weights():
    toy = build_toy_runner(ToyRunSize(env_count=16, steps_per_update=8, episode_ticks=8), seed=4)
    student = _student()
    probe = torch.tensor([[0.2, -0.4]])
    before = student(probe).mean.detach().clone()
    parts = LearnerParts(student, toy.learner.parts.critic, toy.learner.parts.constraint)
    size = ToyRunSize(env_count=16, steps_per_update=8, episode_ticks=8)
    learner = PpoLearner(parts, toy_ppo_config(size), TOY_TERM_NAMES)
    runner = PpoRunner(PointMassEnvironment(16, 8, seed=5), learner)
    assert torch.equal(runner.learner.parts.actor(probe).mean.detach(), before)
    runner.train(2)
    assert not torch.equal(student(probe).mean.detach(), before)


def test_teacher_reads_selected_critic_columns():
    layout = ActorObservationLayout()
    critic_size = layout.size + 5
    every = teacher_columns(TeacherInput(columns="critic"), layout, critic_size)
    assert every == tuple(range(critic_size))
    s1_truth = teacher_columns(TeacherInput(columns="s1_and_truth"), layout, critic_size)
    assert s1_truth == (*range(60), *range(layout.size, critic_size))
    wrapped = PrivilegedTeacherEnvironment(PointMassEnvironment(4, 8, seed=0), (0, 1, 2))
    teacher_inputs, critic_inputs = wrapped.reset()
    assert torch.equal(teacher_inputs, critic_inputs) and wrapped.actor_observation_size == 3
    step = wrapped.step(torch.zeros(4, 1), torch.zeros(4, 1))
    assert torch.equal(step.actor_observations, step.critic_observations)


def test_export_refuses_training_only_modules():
    plain = nn.Sequential(nn.Linear(2, 3), nn.ELU())
    script_for_export(plain)
    target = AuxiliaryTarget(
        name="speed", critic_columns=(0,), loss_kind="mse", scale=1.0, weight=1.0
    )
    heads = AuxiliaryHeads(3, AuxiliaryConfig(targets=(target,), loss_weight=1.0).targets)
    for refused in (nn.Sequential(plain, heads), ShimmedTeacher(Path("teacher.pt"))):
        try:
            script_for_export(refused)
        except TrainingOnlyExportError:
            continue
        raise AssertionError("a training-only module must not be exported")
    try:
        ShimmedTeacher(Path("teacher.pt"))(torch.zeros(1, 4))
    except NotImplementedError:
        return
    raise AssertionError("the arm 4-4 interface must not run until it is built")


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
