"""Risk head: monotone in |u| by construction, training, low-tail reliability, labels."""

from pathlib import Path

import numpy as np
import torch

from deep.s3.risk.labels import GATE_EVENT_NAMES, unsafe_within_horizon
from deep.s3.risk.network import RiskEnsemble, RiskHeadConfig
from deep.s3.risk.reliability import reliability_report
from deep.s3.risk.training import RiskTrainingOptions, RiskTrainingSet, fit_risk_ensemble
from tests.s3 import run_checks

FEATURE_COUNT = 4


def _ensemble() -> RiskEnsemble:
    torch.manual_seed(0)
    return RiskEnsemble(RiskHeadConfig(context_width=16, monotone_width=8), FEATURE_COUNT)


def test_monotone_in_speed(_output: Path) -> None:
    ensemble = _ensemble()
    torch.manual_seed(1)
    for member in ensemble.members:
        for parameter in member.parameters():
            parameter.data.normal_(0.0, 2.0)
    features = torch.randn(64, FEATURE_COUNT).repeat_interleave(50, dim=0)
    direction = torch.randn(64, 3).repeat_interleave(50, dim=0)
    scale = torch.linspace(0, 10, 50).repeat(64)[:, None]
    logits = ensemble.member_logits(features, direction * scale).reshape(5, 64, 50)
    assert (torch.diff(logits, dim=2) >= -1e-5).all()


def _synthetic(row_count: int, seed: int) -> RiskTrainingSet:
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(row_count, FEATURE_COUNT))
    command = rng.uniform(-8, 8, size=(row_count, 3)) * [1, 0.2, 0.3]
    true_logit = 1.2 * np.abs(command[:, 0]) - 6 - 1.5 * features[:, 0]
    label = (rng.uniform(size=row_count) < 1 / (1 + np.exp(-true_logit))).astype(float)
    return RiskTrainingSet(features, command, label)


def test_training_learns_and_reports(_output: Path) -> None:
    ensemble = _ensemble()
    options = RiskTrainingOptions(epoch_count=8, batch_size=256, learning_rate=1e-2, base_seed=0)
    losses = fit_risk_ensemble(ensemble, _synthetic(4000, 0), options)
    assert len(losses) == 5 and all(member[-1] < member[0] for member in losses)
    held_out = _synthetic(4000, 1)
    with torch.no_grad():
        mean, spread = ensemble(
            torch.tensor(held_out.features, dtype=torch.float32),
            torch.tensor(held_out.command, dtype=torch.float32),
        )
    assert (spread > 0).any()
    report = reliability_report(mean.numpy(), held_out.label, [0, 0.01, 0.05, 0.2, 1])
    assert report.row_count == 4000 and sum(row.row_count for row in report.bins) == 4000
    assert report.expected_calibration_error < 0.1


def test_reliability_by_hand(_output: Path) -> None:
    report = reliability_report([0.0, 0.004, 0.02, 0.5, 1.0], [0, 1, 0, 1, np.nan], [0, 0.01, 1])
    assert [row.row_count for row in report.bins] == [2, 2]
    assert report.bins[0].observed_rate == 0.5 and np.isclose(report.bins[0].mean_predicted, 0.002)
    expected_error = 0.5 * abs(0.002 - 0.5) + 0.5 * abs(0.26 - 0.5)
    assert np.isclose(report.expected_calibration_error, expected_error)
    assert report.event_count == 2


def test_single_row_feature_statistics_are_finite(_output: Path) -> None:
    ensemble = _ensemble()
    features = torch.ones(1, FEATURE_COUNT)
    ensemble.set_standardisation(features)
    mean, spread = ensemble(features, torch.zeros(1, 3))
    assert torch.isfinite(mean).all() and torch.isfinite(spread).all()


def test_reliability_rejects_nonfinite_and_reports_empty(_output: Path) -> None:
    try:
        reliability_report([np.nan, 0.1], [0, 0], [0, 1])
    except ValueError:
        pass
    else:
        raise AssertionError("nonfinite prediction with a finite label must fail")
    assert np.isnan(reliability_report([0.1], [np.nan], [0, 1]).expected_calibration_error)


def test_extended_label(_output: Path) -> None:
    events = {name: np.zeros(120, dtype=bool) for name in GATE_EVENT_NAMES}
    events["jerk_over_limit"][70] = True
    label = unsafe_within_horizon(events, 0.02, is_episode_complete=False)
    assert label[19] == 0 and label[20] == 1 and label[69] == 1 and np.isnan(label[70])
    assert np.isnan(label[-1]) and label[:70].sum() == 50
    complete = unsafe_within_horizon(events, 0.02, is_episode_complete=True)
    assert complete[70] == 0 and complete[-1] == 0


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run risk-head checks."""
    return run_checks(output_dir, globals())
