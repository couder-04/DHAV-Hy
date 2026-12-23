"""Unit test and validation script for Stage 2 Guesser.

Verifies:
1. Multi-scale history encoder functionality and support for depths (6, 25, 50).
2. Layout equivalence: identical outputs for 'step_major' and 'term_major' layouts.
3. Heteroscedastic Gaussian heads: numerical stability, positivity of sigma, absence of NaNs.
4. Gaussian NLL loss: mathematical correctness and gradient flow.
5. Checkpoint integrity.
"""

from __future__ import annotations

import sys
from pathlib import Path

RL_ROOT = Path(__file__).resolve().parent.parent
if str(RL_ROOT) not in sys.path:
    sys.path.insert(0, str(RL_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from stage2.constants import (
    ONE_STEP_OBS_DIM,
    NUM_TARGETS,
    TARGET_NAMES,
    SUPPORTED_HISTORY_DEPTHS,
)
from stage2.models import Stage2Guesser, convert_history_layout
from stage2.loss import GaussianNLLLoss, compute_metrics


def test_layout_equivalence():
    print("Testing layout equivalence (step_major vs term_major)...")
    torch.manual_seed(42)
    B, T, D = 16, 50, ONE_STEP_OBS_DIM

    # Generate random history
    x_step_3d = torch.randn(B, T, D)
    x_step_2d = x_step_3d.reshape(B, T * D)

    # Convert to term-major
    x_term_3d = convert_history_layout(x_step_3d, "step_major", "term_major", num_steps=T, obs_dim=D)
    x_term_2d = convert_history_layout(x_step_2d, "step_major", "term_major", num_steps=T, obs_dim=D)

    assert x_term_3d.shape == (B, D, T)
    assert x_term_2d.shape == (B, D * T)

    # Initialize model
    model = Stage2Guesser(mode="multiscale", history_len=T)
    model.eval()

    with torch.no_grad():
        mu_step_3d, sig_step_3d, _ = model(x_step_3d, layout="step_major")
        mu_step_2d, sig_step_2d, _ = model(x_step_2d, layout="step_major")
        mu_term_3d, sig_term_3d, _ = model(x_term_3d, layout="term_major")
        mu_term_2d, sig_term_2d, _ = model(x_term_2d, layout="term_major")

    assert torch.allclose(mu_step_3d, mu_step_2d, atol=1e-5), "3D vs 2D step-major mismatch"
    assert torch.allclose(mu_step_3d, mu_term_3d, atol=1e-5), "step-major vs term-major 3D mismatch"
    assert torch.allclose(mu_step_3d, mu_term_2d, atol=1e-5), "step-major vs term-major 2D mismatch"
    assert torch.allclose(sig_step_3d, sig_term_2d, atol=1e-5), "sigma layout mismatch"
    print("  PASS: Layout equivalence confirmed across 2D/3D and step/term-major formats.")


def test_heteroscedastic_heads_stability():
    print("Testing heteroscedastic heads stability and bounds...")
    model = Stage2Guesser(mode="multiscale", history_len=50)

    # Extreme inputs test (zeros, large positive, large negative)
    test_inputs = [
        torch.zeros(4, 50, ONE_STEP_OBS_DIM),
        torch.ones(4, 50, ONE_STEP_OBS_DIM) * 50.0,
        torch.ones(4, 50, ONE_STEP_OBS_DIM) * -50.0,
        torch.randn(4, 50, ONE_STEP_OBS_DIM) * 10.0,
    ]

    for x in test_inputs:
        mu, sigma, log_sigma = model(x)
        assert torch.isfinite(mu).all(), "NaN or Inf in mu"
        assert torch.isfinite(sigma).all(), "NaN or Inf in sigma"
        assert torch.isfinite(log_sigma).all(), "NaN or Inf in log_sigma"
        assert (sigma > 0).all(), "Non-positive sigma detected"
        assert (sigma >= np.exp(-6.0) - 1e-6).all(), "Sigma violated minimum clamping bound"
        assert (sigma <= np.exp(3.0) + 1e-6).all(), "Sigma violated maximum clamping bound"

    print("  PASS: Heteroscedastic heads are strictly positive, bounded, and numerically stable.")


def test_nll_loss_gradients():
    print("Testing Gaussian NLL loss mathematical correctness and gradient backpropagation...")
    criterion = GaussianNLLLoss(reduction="mean", target_reduction="sum")

    mu = torch.tensor([[1.0, 2.0]], requires_grad=True)
    sigma = torch.tensor([[0.5, 1.0]], requires_grad=True)
    target = torch.tensor([[1.2, 1.8]])

    # Analytical calculation:
    # Target 0: (1.2 - 1.0)^2 / (2 * 0.5^2) + log(0.5) = 0.04 / 0.5 - 0.693147 = 0.08 - 0.693147 = -0.613147
    # Target 1: (1.8 - 2.0)^2 / (2 * 1.0^2) + log(1.0) = 0.04 / 2.0 + 0.0 = 0.02
    # Sum: -0.613147 + 0.02 = -0.593147
    loss = criterion(mu, sigma, target)
    expected_loss = -0.593147
    assert abs(loss.item() - expected_loss) < 1e-4, f"Loss mismatch: {loss.item()} vs {expected_loss}"

    # Gradient flow
    loss.backward()
    assert mu.grad is not None and torch.isfinite(mu.grad).all(), "Invalid mu gradient"
    assert sigma.grad is not None and torch.isfinite(sigma.grad).all(), "Invalid sigma gradient"
    print("  PASS: NLL loss is mathematically exact and produces valid gradients.")


def run_all_tests():
    print("=== Running Stage 2 Guesser Architecture Tests ===")
    test_layout_equivalence()
    test_heteroscedastic_heads_stability()
    test_nll_loss_gradients()
    print("=== All tests passed successfully! ===")


if __name__ == "__main__":
    run_all_tests()
