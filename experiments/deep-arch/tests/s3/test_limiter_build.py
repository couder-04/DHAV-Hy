"""Check the D38 conformal rule on hand-made numbers and build the limiter from the values file."""

import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from deep.s3.limiter.belief_layout import GAUSS_HEAD_NAMES
from deep.s3.limiter.build import (
    applies_measured_margin,
    conformal_vector,
    limiter_config,
    spread_thresholds,
)
from deep.s3.limiter.conformal_k import (
    conformal_k,
    conformal_rank,
    head_moments,
    worst_episode_error,
)
from deep.s3.limiter.export import has_torque_speed_cap, load_limiter, save_limiter
from deep.s3.limiter.limiter import S3Limiter
from tests.s3 import run_checks

VALUES = Path(__file__).resolve().parents[2] / "deep/s3/limiter/values_b0_limiter_2026-12-02.json"


def test_conformal_rank_and_k(_scratch: Path) -> None:
    # n = 199, delta 1 %: rank ceil(200 * 0.99) = 198, so k is the 198th smallest error.
    assert conformal_rank(199, 0.01) == 198
    errors = np.arange(1, 200, dtype=float)  # 1 .. 199
    assert conformal_k(errors, 0.01) == 198.0
    # n = 50: rank ceil(51 * 0.99) = 51 > 50, so the bound is not finite.
    assert math.isinf(conformal_k(np.ones(50), 0.01))


def test_worst_episode_error_skips_unlabelled_ticks(_scratch: Path) -> None:
    truth = np.array([1.0, np.nan, 0.5])
    mean = np.array([1.2, 9.0, 0.4])
    sigma = np.array([0.1, 0.1, 0.0])  # zero spread is floored, not divided by
    assert math.isclose(worst_episode_error(truth, mean, sigma), 2.0)  # (1.2 - 1.0) / 0.1
    assert worst_episode_error(np.array([np.nan]), mean[:1], sigma[:1]) is None


def test_two_part_head_moments_match_the_limiter_view(_scratch: Path) -> None:
    # p = 0.5 at a spike value 1.0, off-spike N(0.6, 0.2): mean 0.8, var 0.02 + 0.25*0.16.
    spike = SimpleNamespace(positions=np.array([0]), value=np.array([1.0]))
    heads = SimpleNamespace(gaussian_heads=["grip"], spike=spike)
    rows = SimpleNamespace(
        mean=np.array([[0.6]]), sigma=np.array([[0.2]]), spike_p=np.array([[0.5]])
    )
    mean, sigma = head_moments(heads, rows, "grip")
    np.testing.assert_allclose(mean, [0.8])
    np.testing.assert_allclose(sigma, [math.sqrt(0.02 + 0.04)])


def test_spread_thresholds_name_heads(_scratch: Path) -> None:
    thresholds = spread_thresholds({"grip": 0.2})
    assert thresholds[list(GAUSS_HEAD_NAMES).index("grip")] == 0.2
    assert sum(math.isfinite(value) for value in thresholds) == 1
    try:
        spread_thresholds({"not_a_head": 1.0})
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown head must be refused")


def test_conformal_vector_refuses_unbounded_k(_scratch: Path) -> None:
    conformal = {"head_order": list(GAUSS_HEAD_NAMES), "conformal_k": [2.0] * len(GAUSS_HEAD_NAMES)}
    assert conformal_vector(conformal) == (2.0,) * len(GAUSS_HEAD_NAMES)
    conformal["conformal_k"][0] = math.inf
    try:
        conformal_vector(conformal)
    except ValueError:
        pass
    else:
        raise AssertionError("an unbounded k must be refused")


def test_values_file_builds_and_exports_a_limiter(_scratch: Path) -> None:
    values = json.loads(VALUES.read_text())
    config = limiter_config(values, (2.0,) * len(GAUSS_HEAD_NAMES), margin=0.0)
    assert config.governor.accel_max == (6.0, 2.0, 4.0)
    assert config.b0 is not None and config.b0.torque_headroom_margin == 0.0
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "limiter.pt"
        save_limiter(S3Limiter(config, 3), path)
        limiter = load_limiter(path)
    assert limiter.last_risk_upper.shape == torch.Size([3])


def test_measured_margin_skipped_when_torque_speed_cap_is_off(_scratch: Path) -> None:
    values = json.loads(VALUES.read_text())
    assert applies_measured_margin(values)
    assert applies_measured_margin({key: value for key, value in values.items() if key != "b0"})
    values["b0"] = {**values["b0"], "use_torque_speed_cap": False}
    assert not applies_measured_margin(values)
    config = limiter_config(values, (2.0,) * len(GAUSS_HEAD_NAMES), margin=0.0)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "limiter.pt"
        save_limiter(S3Limiter(config, 3), path)  # no measured margin: must not raise
        assert load_limiter(path).last_risk_upper.shape == torch.Size([3])
        assert not has_torque_speed_cap(load_limiter(path))
        default = limiter_config(
            json.loads(VALUES.read_text()), (2.0,) * len(GAUSS_HEAD_NAMES), margin=0.0
        )
        save_limiter(S3Limiter(default, 3), path)
        assert has_torque_speed_cap(load_limiter(path))


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run limiter build checks."""
    return run_checks(output_dir, globals())
