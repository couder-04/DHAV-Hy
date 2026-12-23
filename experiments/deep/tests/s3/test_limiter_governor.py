"""Governor S-curve, stand deadband, push hold and safe-mode hysteresis."""

from pathlib import Path

import torch

from deep.s3.limiter.belief_layout import GAUSS_HEAD_COUNT
from deep.s3.limiter.config import GovernorConfig, PushHoldConfig, SafeModeConfig, StandConfig
from deep.s3.limiter.governor import JerkLimitedGovernor
from deep.s3.limiter.holds import PushHold, StandDeadband
from deep.s3.limiter.safe_mode import SafeMode
from tests.s3 import run_checks

TICK_S = 0.02


def _run_step(target: list[float], tick_count: int) -> tuple[torch.Tensor, JerkLimitedGovernor]:
    config = GovernorConfig(accel_max=(3.6, 2.0, 4.0), jerk_max=(10.0, 5.0, 20.0))
    governor = JerkLimitedGovernor(config, batch_size=1)
    limit = torch.tensor([config.accel_max])
    commands = [governor(torch.tensor([target]), limit)[0] for _ in range(tick_count)]
    return torch.stack(commands), governor


def test_step_becomes_s_curve(_output: Path) -> None:
    target = [6.0, -0.8, 1.5]
    commands, _ = _run_step(target, 400)
    padded = torch.cat((torch.zeros(1, 3), commands))
    rate = torch.diff(padded, dim=0) / TICK_S
    jerk = torch.diff(torch.cat((torch.zeros(1, 3), rate)), dim=0) / TICK_S
    assert (rate.abs() <= torch.tensor([3.6, 2.0, 4.0]) + 1e-4).all()
    assert (jerk.abs() <= torch.tensor([10.0, 5.0, 20.0]) + 1e-2).all()
    torch.testing.assert_close(commands[-1], torch.tensor(target))
    overshoot = commands * torch.sign(torch.tensor(target)) - torch.tensor(target).abs()
    assert (overshoot <= 1e-5).all()
    assert commands[5, 0] < 0.1  # J t^2 / 2 = 0.072 m/s after 0.12 s: no step


def test_reset_restores_initial_state(_output: Path) -> None:
    _, governor = _run_step([2.0, 0.0, 0.0], 20)
    assert governor.command.abs().sum() > 0
    governor.reset(torch.tensor([True]))
    assert governor.command.abs().sum() == 0 and governor.command_rate.abs().sum() == 0


def test_stand_and_push_hold(_output: Path) -> None:
    stand = StandDeadband(StandConfig(deadband=(0.05, 0.05, 0.05)))
    target, is_standing = stand(torch.tensor([[0.01, -0.02, 0.0], [0.3, 0.0, 0.0]]))
    assert is_standing.tolist() == [True, False] and target[0].abs().sum() == 0
    hold = PushHold(PushHoldConfig(0.5, 0.09, 1.0), batch_size=1, tick_s=TICK_S)
    states = [bool(hold(torch.tensor([p]))) for p in (0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)]
    assert states == [True, True, True, True, True, False, False]


def test_safe_mode_hysteresis(_output: Path) -> None:
    thresholds = (1.0,) + (float("inf"),) * (GAUSS_HEAD_COUNT - 1)
    config = SafeModeConfig(thresholds, 0.04, 0.5, 0.06, 0.3, 2.0)
    safe = SafeMode(config, batch_size=1, tick_s=TICK_S, risk_budget=0.1)

    def step(spread: float, risk: float) -> bool:
        spreads = torch.zeros(1, GAUSS_HEAD_COUNT)
        spreads[0, 0] = spread
        return bool(safe(spreads, torch.tensor([risk])))

    assert step(2.0, 0.0)  # wide spread enters at once
    assert step(0.7, 0.0)  # below entry but above the exit band: stays
    assert [step(0.1, 0.0) for _ in range(3)] == [True, True, False]
    assert [step(0.1, 0.5) for _ in range(3)] == [False, False, True]  # risk dwell
    safe.reset()
    assert not bool(safe.is_safe[0])


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run governor and hold checks."""
    return run_checks(output_dir, globals())
