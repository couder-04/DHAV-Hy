"""The full limiter: eager vs TorchScript on random inputs, a 200-tick sequence, save / load."""

from dataclasses import replace
from pathlib import Path

import torch

from deep.s3.limiter.belief_layout import bern_column, gauss_column
from deep.s3.limiter.contract import S3_OUTPUT_SIZE, S3_OUTPUT_SLICES
from deep.s3.limiter.export import load_limiter, save_limiter, script_limiter
from deep.s3.limiter.limiter import S3Limiter
from deep.s3.risk.network import RiskEnsemble, RiskHeadConfig
from tests.s3 import run_checks
from tests.s3.limiter_fixtures import level_frame, make_config, nominal_belief

BATCH_SIZE = 4


def _limiter(*, has_risk: bool) -> S3Limiter:
    torch.manual_seed(0)
    risk = RiskEnsemble(RiskHeadConfig(context_width=16, monotone_width=8)) if has_risk else None
    return S3Limiter(make_config(), BATCH_SIZE, risk).eval()


def _inputs(generator: torch.Generator, tick_index: int):
    mean, sigma, probability = nominal_belief(BATCH_SIZE)
    mean[:, gauss_column("slope")] = torch.randn(BATCH_SIZE, generator=generator) * 5
    mean[:, gauss_column("payload")] = torch.rand(BATCH_SIZE, generator=generator) * 10
    probability[:, bern_column("push_recent")] = float(tick_index % 60 == 30)
    spread = torch.rand(mean.shape, generator=generator) * 0.05
    command = torch.tensor([[8.0, 0.3, 0.5], [0.0, 0.0, 0.0], [-2.0, -1.5, -3.0], [4.0, 0.0, 0.0]])
    if tick_index > 100:
        command = command * 0.2
    return command, (mean, sigma, probability), spread, level_frame(BATCH_SIZE)


def _sequence(limiter, tick_count: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        return torch.stack(
            [limiter(*_inputs(generator, tick_index)) for tick_index in range(tick_count)]
        )


def test_scripted_equals_eager(_output: Path) -> None:
    for has_risk in (False, True):
        eager, scripted = _limiter(has_risk=has_risk), script_limiter(_limiter(has_risk=has_risk))
        eager_outputs, scripted_outputs = _sequence(eager, 200), _sequence(scripted, 200)
        assert eager_outputs.shape == (200, BATCH_SIZE, S3_OUTPUT_SIZE)
        torch.testing.assert_close(scripted_outputs, eager_outputs)
        assert torch.isfinite(eager_outputs).all()


def test_contract_semantics(_output: Path) -> None:
    outputs = _sequence(_limiter(has_risk=False), 200)
    start, _ = S3_OUTPUT_SLICES["command_u"]
    command_u = outputs[..., start : start + 3]
    vx_max = outputs[..., S3_OUTPUT_SLICES["vx_max"][0]]
    assert (command_u[:30, :, 0] <= vx_max[:30] + 1e-5).all()  # before any push
    # A cap drop (push hold at tick 30) is followed by a jerk-limited ramp, so u may sit
    # briefly above the new cap; it never leaves the declared range and settles under the cap.
    assert (command_u[..., 0] <= 10.0 + 1e-5).all() and (command_u[..., 0] >= -1.0 - 1e-5).all()
    assert (command_u[-1, :, 0] <= vx_max[-1] + 1e-5).all()
    stand = outputs[:, 1, S3_OUTPUT_SLICES["stand_flag"][0]]
    assert (stand == 1).all() and command_u[:, 1].abs().max() == 0
    assert outputs[:, :, S3_OUTPUT_SLICES["p_fall"][0]].abs().max() == 0
    push = outputs[:, 0, S3_OUTPUT_SLICES["push_hold_flag"][0]]
    assert push[30] == 1 and push[29] == 0


def test_reset_and_round_trip(_output: Path) -> None:
    limiter = _limiter(has_risk=True)
    path = _output / "s3_limiter.pt"
    save_limiter(limiter, path)
    loaded = load_limiter(path)
    torch.testing.assert_close(_sequence(loaded, 50), _sequence(_limiter(has_risk=True), 50))
    loaded.reset(None)
    assert loaded.governor.command.abs().sum() == 0
    first = _sequence(loaded, 10)
    loaded.reset(None)
    torch.testing.assert_close(_sequence(loaded, 10), first)


def test_integer_declared_bounds_script(_output: Path) -> None:
    config = make_config()
    config = replace(config, declared=replace(config.declared, vx_min_m_s=-1))
    assert torch.isfinite(_sequence(script_limiter(S3Limiter(config, BATCH_SIZE)), 1)).all()


def test_governor_directional_limits_on_target_drop(_output: Path) -> None:
    config = make_config()
    config = replace(config, governor=replace(config.governor, use_directional_rate_limits=True))
    limiter = S3Limiter(config, 1)
    limiter.governor.command[0, 0] = 1.0
    limiter.governor.command_rate[0, 0] = 3.0
    caps = torch.tensor([[4.0, -1.0, 1.0, 2.0, 1.96, 3.92, 1.0]])
    new_command = limiter._govern(torch.zeros(1, 3), caps)
    jerk = ((new_command[0, 0] - 1.0) / config.governor.tick_s - 3.0) / config.governor.tick_s
    assert abs(jerk) <= config.governor.jerk_max[0] + 1e-3


def test_risk_selects_largest_admissible_candidate(_output: Path) -> None:
    class CandidateRisk(torch.nn.Module):
        def forward(self, features, commands):
            speed = commands[:, 0]
            rising_member = (speed > 0.5) * 0.4
            probabilities = torch.stack([rising_member] + [torch.full_like(speed, 0.5)] * 4)
            return probabilities.mean(dim=0), probabilities.std(dim=0, correction=0)

    config = make_config()
    risk = replace(
        config.risk_selection,
        candidate_count=3,
        risk_budget_per_s=0.55,
        use_largest_admissible=True,
    )
    limiter = S3Limiter(replace(config, risk_selection=risk), 1, CandidateRisk())
    target = torch.tensor([[1.0, 0.0, 0.0]])
    torch.testing.assert_close(limiter._select_by_risk(torch.zeros(1, 1), target), target)


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run limiter export checks."""
    return run_checks(output_dir, globals())
