"""D109 report checks: saved-prediction floor occupancy (Q2) and the independent prior (Q14)."""

import json
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from deep.s2.losses import prior_losses
from deep.standard_report.best_checkpoint import best_state
from deep.standard_report.floor_occupancy import occupancy_rows
from deep.standard_report.independent_prior import independent_heads, independent_prior_model
from deep.standard_report.prediction_rows import ScoreHeads
from deep.standard_report.spike_scoring import SpikeLayout
from deep.training.hashing import sha_file
from deep.training.raw_sets import Scalers


def floor_from_saved_predictions():
    """Raw sigma = saved sigma / c_k; a tick within 1 % of the floor counts as on it."""
    raw_sigma = np.array([[0.010, 2.0], [0.0100005, 3.0], [0.5, 0.1], [0.010, 0.1]])
    scales = {"speed": 2.0, "grip": 4.0}
    predictions = {
        "guesses": ["speed", "fell", "grip"],
        "kinds": ["gauss", "bern", "gauss"],
        "Y": np.array([[1.0, 0, 1.0], [1.0, 1, np.nan], [1.0, 0, 1.0], [np.nan, 0, 1.0]]),
        "sigma": raw_sigma * np.array([2.0, 4.0]),
    }
    rows = occupancy_rows(predictions, np.array([0.01, 0.1]), scales, "val_score")
    by_head = {row["head"]: row for row in rows}
    assert by_head["speed"]["rows"] == 3 and by_head["speed"]["rows_on_floor"] == 2
    assert by_head["grip"]["rows"] == 3 and by_head["grip"]["rows_on_floor"] == 2
    assert by_head["grip"]["c_k"] == 4.0 and by_head["speed"]["share_on_floor"] == 2 / 3


def independent_prior():
    """Every scaler comes from --prior; the quantile prior keeps its physical value."""
    trained_sc = SimpleNamespace(
        y_m=torch.tensor([1.0, 0.0, 0.5]), y_s=torch.tensor([2.0, 1.0, 0.25])
    )
    quantile = {"position": 1, "tau": 0.1, "prior": -1.0}  # Gaussian head 1 = guess index 2
    model = SimpleNamespace(
        sc=trained_sc,
        gauss_indices=[0, 2],
        bern_indices=[1],
        base_rate=np.array([0.9]),
        config=SimpleNamespace(spike_positions=None, extra={"grip_quantile": quantile}),
    )
    prior = SimpleNamespace(
        scalers=Scalers(
            np.empty(0),
            np.empty(0),
            np.array([3.0, 0.0, 0.0]),
            np.array([1.0, 1.0, 0.5]),
            np.array([0.2]),
        )
    )
    prior_model = independent_prior_model(SimpleNamespace(model=model, prior=prior))
    assert prior_model.sc.y_m.tolist() == [3.0, 0.0, 0.0] and prior_model.base_rate[0] == 0.2
    physical = 0.5 + 0.25 * -1.0
    assert prior_model.config.extra["grip_quantile"]["prior"] == (physical - 0.0) / 0.5
    assert model.sc is trained_sc and quantile["prior"] == -1.0 and model.base_rate[0] == 0.9
    labels = np.array([[3.0, 1.0, 0.25], [4.0, 0.0, 0.5]])
    losses = prior_losses(prior_model, labels)
    assert np.isclose(losses[0], 0.25 + 0.5 * np.log(2 * np.pi))  # z = 0 and 1 with sd 1
    assert np.isclose(losses[1], 0.5 * (0.0 + 0.1 * 0.5))  # pinball, residuals 0 and 0.5
    assert np.isclose(losses[2], -0.5 * (np.log(0.2) + np.log(0.8)))


def independent_spikes():
    """Only supervised, finite training labels contribute to the C1 gate prior."""

    def gaussian(names):
        assert names == ["cmd_delay_ms"]
        return np.array([3.0]), np.array([2.0]), np.array([2.0])

    def episodes(sets):
        assert sets == ("train",)
        yield SimpleNamespace(
            is_supervised=np.array([True, False, True, True]),
            get_labels=lambda names, modes: np.array([[0.0], [0.0], [2.0], [np.nan]]),
        )

    layout = SpikeLayout(
        np.array([0]),
        np.array([0.0]),
        np.array([0.1]),
        np.array([0.9]),
        np.array([9.0]),
        np.array([4.0]),
    )
    heads = ScoreHeads(["cmd_delay_ms"], SimpleNamespace(gaussian=gaussian), layout)
    changed = independent_heads(heads, SimpleNamespace(episodes=episodes), None).spike
    assert changed.share.tolist() == [0.5] and heads.spike.share.tolist() == [0.9]
    assert changed.off_spike_mean.tolist() == [3.0] and changed.off_spike_sd.tolist() == [2.0]


def best_receipt():
    """The trainer's best weights and archived calibration replace final-run values."""
    with TemporaryDirectory(prefix="round4-best-", dir="/tmp") as scratch:
        root = Path(scratch)
        path = root / "checkpoint" / "best.pt"
        path.parent.mkdir()
        archive = root / "best"
        archive.mkdir()
        config = {"extra": {}}
        state = {"sc.calib": torch.tensor([1.0, 1.0]), "weight": torch.tensor([7.0])}
        torch.save({"cfg": config, "update": 3, "model": state}, path)
        scales = {"cmd_delay_ms": 1.5}
        calibration = archive / "calibration.json"
        calibration.write_text(json.dumps({"c_k": scales}))
        receipt = {
            "checkpoint_sha256": sha_file(path),
            "updates": 3,
            "split": "split",
            "c_k": scales,
            "files": {"calibration.json": sha_file(calibration)},
        }
        (archive / "DONE.json").write_text(json.dumps(receipt))
        final = {"cfg": config, "update": 9, "guesses": ["fell", "cmd_delay_ms"]}
        chosen = best_state(path, final, {"best_update": 3, "split": "split"})
        assert chosen["update"] == 3 and chosen["best_predictions"] == archive
        assert chosen["state_dict"]["sc.calib"].tolist() == [1.0, 1.5]
        assert chosen["state_dict"]["weight"].item() == 7.0


def run():
    """Run the CPU report checks."""
    results = []
    for test in (floor_from_saved_predictions, independent_prior, independent_spikes, best_receipt):
        try:
            test()
        except Exception:
            results.append((test.__name__, "FAIL", traceback.format_exc()))
        else:
            results.append((test.__name__, "pass", ""))
    return results
