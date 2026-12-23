"""Check all five label-only tables on hand-computable synthetic episodes."""

import math
from pathlib import Path

import numpy as np

from deep.s2.targets import HEAD_BY_NAME
from deep.standard_report.data_steps import DataStepOptions, run_data_steps
from deep.standard_report.episode_source import SCREEN_HEADS
from tests.standard_report.fixtures import SyntheticSource, make_episode, select_row, suite_main


def toy_source() -> SyntheticSource:
    """Return train labels with mean and sigma 1 and balanced Bernoulli labels."""
    binary_heads = [head for head in SCREEN_HEADS if HEAD_BY_NAME[head].kind == "bern"]

    def labels(value: int, positive: int) -> dict:
        return {
            "vx": value,
            "grip": value,
            "payload": value,
            **dict.fromkeys(binary_heads, positive),
        }

    return SyntheticSource(
        [
            make_episode("train", 0, labels(0, 0)),
            make_episode("train", 1, labels(2, 1)),
            make_episode("val_fit", 2, labels(0, 0) | {"vx": 2, "grip": 1}),
            make_episode("val_score", 3, labels(2, 1) | {"grip": 1}),
            make_episode("val_heldout", 4, labels(2, 0) | {"grip": 1}),
        ]
    )


def run(out_dir: Path) -> list[tuple[str, str, str]]:
    """Fit and score the tiny source using one CPU worker."""
    run_data_steps(
        toy_source(),
        out_dir,
        ["priors", "label_stats", "kinematic", "hand_stores", "ridge"],
        DataStepOptions(worker_count=1),
    )
    prior = select_row(out_dir / "priors.csv", head="vx", split="val_score")
    assert int(prior["n"]) == 8
    np.testing.assert_allclose(
        [float(prior["mu_0"]), float(prior["sigma_0"]), float(prior["floored_loss"])],
        [1, 1, (1 + math.log(2 * math.pi)) / 2],
    )
    stats = select_row(out_dir / "label_stats.csv", head="payload")
    assert int(stats["n"]) == 16
    np.testing.assert_allclose(
        [float(stats["mean"]), float(stats["p50"]), float(stats["spike_share"])], [1, 1, 0.5]
    )
    audit = select_row(out_dir / "label_stats_episodes.csv", episode="synthetic/0")
    assert float(audit["max_period_error_s"]) == 0
    assert float(audit["mass_offset_kg"]) == 0
    kinematic = select_row(
        out_dir / "kinematic_baselines.csv", head="vx", split="val_score", method="wheel_lock"
    )
    np.testing.assert_allclose(float(kinematic["nll_gain"]), math.log(2))
    grip = select_row(out_dir / "hand_stores.csv", head="grip", split="val_score")
    np.testing.assert_allclose(float(grip["nll_gain"]), 0.5)
    payload = select_row(out_dir / "hand_stores.csv", head="payload", split="val_score")
    assert int(payload["n"]) == 0
    ridge = select_row(out_dir / "ridge_baseline.csv", head="vx", split="val_score")
    np.testing.assert_allclose(float(ridge["nll_gain"]), 0, atol=1e-7)
    logistic = select_row(out_dir / "ridge_baseline.csv", head="push_recent", split="val_score")
    np.testing.assert_allclose(float(logistic["nll"]), math.log(2), atol=1e-7)
    return [("standard_report_data_tables", "pass", "priors, labels, kinematic, stores, ridge")]


if __name__ == "__main__":
    suite_main(run)
