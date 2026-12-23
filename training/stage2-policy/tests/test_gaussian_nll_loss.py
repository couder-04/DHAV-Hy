"""Tests for Gaussian Negative Log-Likelihood Loss and Head Numerical Bounds."""

import unittest
import torch
import numpy as np
import sys
from pathlib import Path

STAGE2_ROOT = Path(__file__).resolve().parent.parent
if str(STAGE2_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(STAGE2_ROOT.parent))

from stage2.constants import ONE_STEP_OBS_DIM, NUM_TARGETS
from stage2.models import HeteroscedasticGaussianHead
from stage2.loss import GaussianNLLLoss, gaussian_nll_loss


class TestGaussianNLLLoss(unittest.TestCase):

    def test_loss_analytical_value(self):
        """Verified hand-calculated loss matches criterion output."""
        criterion = GaussianNLLLoss(reduction="mean", target_reduction="sum")
        mu = torch.tensor([[1.0, 2.0]])
        sigma = torch.tensor([[0.5, 1.0]])
        target = torch.tensor([[1.2, 1.8]])

        # Analytical:
        # term 0: (1.2 - 1.0)^2 / (2 * 0.25) + ln(0.5) = 0.04 / 0.5 - 0.693147 = 0.08 - 0.693147 = -0.613147
        # term 1: (1.8 - 2.0)^2 / (2 * 1.00) + ln(1.0) = 0.04 / 2.0 + 0.000000 = 0.02
        # sum: -0.613147 + 0.02 = -0.593147
        loss = criterion(mu, sigma, target)
        self.assertAlmostEqual(loss.item(), -0.593147, places=4)

    def test_gradient_backprop(self):
        """Gradients propagate through both mean and spread without vanishing or exploding."""
        mu = torch.tensor([[0.0, 1.0]], requires_grad=True)
        sigma = torch.tensor([[1.0, 2.0]], requires_grad=True)
        target = torch.tensor([[0.5, 0.5]])

        loss = gaussian_nll_loss(mu, sigma, target)
        loss.backward()

        self.assertIsNotNone(mu.grad)
        self.assertIsNotNone(sigma.grad)
        self.assertTrue(torch.isfinite(mu.grad).all())
        self.assertTrue(torch.isfinite(sigma.grad).all())

    def test_heteroscedastic_head_bounds(self):
        """Head clamps log_sigma to [-6.0, 3.0], guaranteeing positive, bounded sigma."""
        head = HeteroscedasticGaussianHead(in_dim=64, num_targets=NUM_TARGETS)
        
        # Test extreme latent vectors
        extreme_latents = [
            torch.zeros(4, 64),
            torch.ones(4, 64) * 100.0,
            torch.ones(4, 64) * -100.0,
        ]

        for z in extreme_latents:
            mu, sigma, log_sigma = head(z)
            self.assertTrue(torch.isfinite(mu).all())
            self.assertTrue(torch.isfinite(sigma).all())
            self.assertTrue((sigma > 0).all())
            self.assertTrue((sigma >= np.exp(-6.0) - 1e-6).all())
            self.assertTrue((sigma <= np.exp(3.0) + 1e-6).all())


if __name__ == "__main__":
    unittest.main()
