"""Round 3 fixes F1-F3 (spike heads, sigma floor fraction, loss clip) on hand cases (D54)."""

import math
import traceback

import numpy as np
import torch

from deep.s2 import losses
from deep.s2.networks import GuesserConfig, build, to_units
from deep.s2.networks.spike_heads import fit_spike
from deep.s2.spike_losses import spike_prior_nll


def spike_model(*, sigma_floor_fraction=None):
    """Return a tiny tcn with two Gaussian heads (the first a spike head at 0) and one yes/no."""
    torch.manual_seed(3)
    config = GuesserConfig(
        0,
        3,
        ["gauss", "gauss", "bern"],
        {},
        extra={"arch": "tcn", "scale": 0.12},
        spike_heads="auto",
        sigma_floor_fraction=sigma_floor_fraction,
        spike_positions=(0,),
    )
    model = build(config, 0)
    labels = np.array([[0.0, 1.0, 0.0]] * 9 + [[2.0, 3.0, 1.0], [4.0, 5.0, 0.0]])
    fit = fit_spike(labels[:, 0], 0, is_automatic=True)
    model.sc.set_spike_fits([0, 1], [fit])
    return model, fit


def test_spike_detection():
    labels = np.r_[np.zeros(90), np.linspace(1, 2, 10)]
    fit = fit_spike(labels, 0, is_automatic=True)
    assert fit is not None and fit.value == 0.0 and abs(fit.share - 0.9) < 1e-12
    off_spike = np.linspace(1, 2, 10)
    assert abs(fit.off_spike_mean - off_spike.mean()) < 1e-12
    assert abs(fit.off_spike_sd - off_spike.std()) < 1e-12
    assert fit_spike(np.r_[np.zeros(40), np.linspace(1, 2, 60)], 0, is_automatic=True) is None
    assert fit_spike(np.r_[np.zeros(40), np.linspace(1, 2, 60)], 0, is_automatic=False) is not None


def test_two_part_loss_by_hand():
    model, fit = spike_model()
    output = {
        "mu": torch.tensor([[0.3, 0.0]]).repeat(3, 1),
        "logsig": torch.tensor([[math.log(0.5), 0.0]]).repeat(3, 1),
        "spike_logit": torch.tensor([[1.2]]).repeat(3, 1),
        "logit": torch.zeros(3, 1),
    }
    labels = torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]])
    nll, is_valid = losses.gaussian_nll(model, output, labels)
    probability = 1 / (1 + math.exp(-1.2))
    assert abs(nll[0, 0].item() + math.log(probability)) < 1e-5
    standardised = (3.0 - fit.off_spike_mean) / fit.off_spike_sd
    residual = (standardised - 0.3) / 0.5
    gaussian = 0.5 * residual**2 + math.log(0.5) + 0.5 * math.log(2 * math.pi)
    assert abs(nll[1, 0].item() - (gaussian - math.log(1 - probability))) < 1e-4
    assert not bool(is_valid[2, 0]) and nll[2, 0].item() == 0.0
    parts = losses.spike_parts(model, output, labels)
    assert parts.spike_count.tolist() == [2] and parts.off_spike_count.tolist() == [1]


def test_two_part_prior_by_hand():
    model, fit = spike_model()
    labels = np.array([[0.0, 1.0, 0.0], [3.0, 1.0, 0.0]])
    standardised = (labels[:, 0] - fit.off_spike_mean) / fit.off_spike_sd
    gaussian = np.c_[0.5 * standardised**2 + 0.5 * math.log(2 * math.pi), np.zeros(2)]
    spike_prior_nll(model, labels, gaussian)
    share = fit.share
    assert abs(gaussian[0, 0] + math.log(share)) < 1e-9
    expected = 0.5 * standardised[1] ** 2 + 0.5 * math.log(2 * math.pi) - math.log1p(-share)
    assert abs(gaussian[1, 0] - expected) < 1e-9


def test_mixture_mean_and_spread():
    model, fit = spike_model()
    model.eval()
    with torch.no_grad():
        output = model(None, torch.zeros(1, 4, 3))
        predictions = to_units(model, output)
    probability = torch.sigmoid(output["spike_logit"][..., 0])
    mean = fit.off_spike_mean + fit.off_spike_sd * output["mu"][..., 0]
    sigma = fit.off_spike_sd * output["logsig"][..., 0].exp()
    expected_mean = probability * fit.value + (1 - probability) * mean
    spread = torch.sqrt(
        (1 - probability) * sigma**2 + probability * (1 - probability) * (fit.value - mean) ** 2
    )
    assert torch.allclose(predictions["spike_p"][..., 0], probability, atol=1e-6)
    assert torch.allclose(predictions["mean"][..., 0].float(), expected_mean.float(), atol=1e-4)
    assert torch.allclose(predictions["spread"][..., 0].float(), spread.float(), atol=1e-4)


def test_loss_clip_by_hand():
    model, _ = spike_model()
    clip_nats = 20.0
    switch = math.sqrt(2 * clip_nats)
    for residual in (1.5, switch + 4.0):
        output = {"mu": torch.zeros(1, 2), "logsig": torch.zeros(1, 2), "logit": torch.zeros(1, 1)}
        output["spike_logit"] = torch.full((1, 1), 50.0)
        target = model.sc.y_m[1].item() + residual * model.sc.y_s[1].item()
        labels = torch.tensor([[0.0, target, 0.0]])
        clipped, _ = losses.gaussian_nll(model, output, labels, loss_clip_nats=clip_nats)
        unclipped, _ = losses.gaussian_nll(model, output, labels)
        quadratic = 0.5 * residual**2
        huber = quadratic if residual <= switch else switch * residual - 0.5 * switch**2
        constant = 0.5 * math.log(2 * math.pi)
        assert abs(clipped[0, 1].item() - (huber + constant)) < 1e-3
        assert abs(unclipped[0, 1].item() - (quadratic + constant)) < 1e-3


def test_sigma_floor_fraction():
    model, _ = spike_model(sigma_floor_fraction=0.01)
    output = {
        "mu": torch.zeros(1, 2),
        "logsig": torch.full((1, 2), -20.0),
        "logsig_raw": torch.full((1, 2), -20.0),
        "spike_logit": torch.zeros(1, 1),
        "logit": torch.zeros(1, 1),
    }
    predictions = to_units(model, output)
    floor = 0.01 * model.sc.y_s[:2]
    assert torch.all(predictions["sigma"][0, :2] >= floor * (1 - 1e-5)), predictions["sigma"]


def test_spike_off_is_unchanged():
    torch.manual_seed(5)
    config = GuesserConfig(0, 3, ["gauss", "bern"], {}, extra={"arch": "tcn", "scale": 0.12})
    model = build(config, 0)
    assert not model.config.spike_positions
    output = model(None, torch.zeros(1, 4, 3))
    assert "spike_logit" not in output and "spike_p" not in to_units(model, output)


def run(_out=None):
    results = []
    for check in (
        test_spike_detection,
        test_two_part_loss_by_hand,
        test_two_part_prior_by_hand,
        test_mixture_mean_and_spread,
        test_loss_clip_by_hand,
        test_sigma_floor_fraction,
        test_spike_off_is_unchanged,
    ):
        try:
            check()
            results.append((check.__name__, "pass", ""))
        except Exception:
            results.append((check.__name__, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    checks = run()
    for name, status, note in checks:
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
    raise SystemExit(any(status == "FAIL" for _, status, _ in checks))
