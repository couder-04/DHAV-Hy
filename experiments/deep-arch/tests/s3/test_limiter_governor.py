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


def test_reset_clears_nonfinite_rows(_output: Path) -> None:
    _, governor = _run_step([2.0, 0.0, 0.0], 1)
    governor.command[0, 0] = float("nan")
    governor.command_rate[0, 0] = float("inf")
    governor.reset(torch.tensor([True]))
    assert torch.equal(governor.command, torch.zeros(1, 3))
    assert torch.equal(governor.command_rate, torch.zeros(1, 3))


def test_snap_preserves_rate_for_next_jerk_limit(_output: Path) -> None:
    config = GovernorConfig((5.0,) * 3, (10.0,) * 3, use_directional_rate_limits=True)
    governor = JerkLimitedGovernor(config, batch_size=1)
    limits = torch.full((1, 3), 5.0)
    snapped = governor(torch.tensor([[-0.0039, 0.0, 0.0]]), limits)
    next_command = governor(torch.tensor([[1.0, 0.0, 0.0]]), limits)
    jerk = (next_command - 2 * snapped) / TICK_S**2
    assert jerk.abs().max() <= 10.001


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


def test_safe_mode_zero_exit_dwell_still_requires_calm(_output: Path) -> None:
    safe = SafeMode(
        SafeModeConfig((1.0,) * GAUSS_HEAD_COUNT, 0.1, 0.5, 0.0, 0.3, 2.0),
        batch_size=1,
        tick_s=TICK_S,
        risk_budget=0.1,
    )
    risk = torch.zeros(1)
    assert safe(torch.full((1, GAUSS_HEAD_COUNT), 2.0), risk).item()
    assert safe(torch.full((1, GAUSS_HEAD_COUNT), 0.8), risk).item()
    assert not safe(torch.full((1, GAUSS_HEAD_COUNT), 0.4), risk).item()


def test_safe_mode_scripted_integer_dwell(_output: Path) -> None:
    safe = torch.jit.script(
        SafeMode(
            SafeModeConfig((1.0,) * GAUSS_HEAD_COUNT, 0.1, 0.5, 0.1, 0.3, 2.0, True),
            batch_size=1,
            tick_s=TICK_S,
            risk_budget=0.1,
        )
    )
    spread, safe_risk, high_risk = torch.zeros(1, GAUSS_HEAD_COUNT), torch.zeros(1), torch.ones(1)
    assert [safe(spread, high_risk).item() for _ in range(6)] == [False] * 5 + [True]
    assert [safe(spread, safe_risk).item() for _ in range(5)] == [True] * 4 + [False]


def test_push_hold_expires_on_integer_boundary(_output: Path) -> None:
    hold = PushHold(PushHoldConfig(0.5, 0.2, 1.0, use_integer_ticks=True), 1, TICK_S)
    assert hold(torch.ones(1)).item()
    assert [hold(torch.zeros(1)).item() for _ in range(10)] == [True] * 9 + [False]


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run governor and hold checks."""
    return run_checks(output_dir, globals())
