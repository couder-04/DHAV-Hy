"""Two-part report scoring of spike heads (F1, D54): losses by hand and the checkpoint layout."""

import math
import traceback
from pathlib import Path

import numpy as np

from deep.standard_report.spike_scoring import SpikeLayout, spike_losses


def test_spike_losses_by_hand():
    layout = SpikeLayout(
        positions=np.array([0]),
        value=np.array([0.0]),
        tolerance=np.array([1e-6]),
        share=np.array([0.9]),
        off_spike_mean=np.array([2.0]),
        off_spike_sd=np.array([0.5]),
    )
    labels = np.array([[0.0], [3.0], [np.nan]])
    mean, sigma, spike_p = np.full((3, 1), 2.5), np.full((3, 1), 1.0), np.full((3, 1), 0.8)
    model, prior = spike_losses(layout, labels, (mean, sigma), spike_p)
    constant = 0.5 * math.log(2 * math.pi)
    assert abs(model[0, 0] + math.log(0.8)) < 1e-12
    assert abs(model[1, 0] - (0.5 * 0.25 + constant - math.log(0.2))) < 1e-12
    assert abs(prior[0, 0] + math.log(0.9)) < 1e-12
    expected_prior = 0.5 * (1.0 / 0.5) ** 2 + math.log(0.5) + constant - math.log(0.1)
    assert abs(prior[1, 0] - expected_prior) < 1e-12
    assert np.isnan(model[2, 0]) and np.isnan(prior[2, 0])


def test_layout_from_a_round3_checkpoint(out: Path):
    """The dry round 3 job's checkpoint gives a layout whose buffers match the trainer's fit."""
    import torch  # noqa: PLC0415

    from deep.s2.networks import GuesserConfig, build  # noqa: PLC0415
    from deep.s2.networks.spike_heads import fit_spike  # noqa: PLC0415
    from deep.standard_report.spike_scoring import load_spike_layout  # noqa: PLC0415

    config = GuesserConfig(
        0, 3, ["gauss", "bern", "gauss"], {}, extra={"arch": "tcn", "scale": 0.12},
        spike_heads="auto", spike_positions=(1,),
    )  # fmt: skip
    model = build(config, 0)
    fit = fit_spike(np.r_[np.full(9, 0.02), [0.03]], 1, is_automatic=True)
    model.sc.set_spike_fits([0, 2], [fit])
    (out / "checkpoint").mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "cfg": config.to_dict()}, out / "checkpoint" / "best.pt"
    )
    (out / "best").mkdir(exist_ok=True)
    layout = load_spike_layout(out / "best", [0, 2])
    assert layout is not None and layout.positions.tolist() == [1]
    assert layout.value[0] == fit.value and abs(layout.share[0] - fit.share) < 1e-12
    assert abs(layout.off_spike_mean[0] - fit.off_spike_mean) < 1e-6


def run(out: Path) -> list[tuple[str, str, str]]:
    results = []
    for check, needs_dir in (
        (test_spike_losses_by_hand, False),
        (test_layout_from_a_round3_checkpoint, True),
    ):
        try:
            check(out / check.__name__) if needs_dir else check()
            results.append((check.__name__, "pass", ""))
        except Exception:
            results.append((check.__name__, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        checks = run(Path(sys.argv[1] if len(sys.argv) > 1 else scratch))
    for name, status, note in checks:
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
    raise SystemExit(any(status == "FAIL" for _, status, _ in checks))
