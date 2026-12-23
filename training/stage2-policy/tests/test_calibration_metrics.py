"""Tests for Statistical Calibration and Metric Computation."""

import unittest
import torch
import numpy as np
import sys
from pathlib import Path

STAGE2_ROOT = Path(__file__).resolve().parent.parent
if str(STAGE2_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(STAGE2_ROOT.parent))

from stage2.loss import compute_metrics


class TestCalibrationMetrics(unittest.TestCase):

    def test_perfect_prediction_metrics(self):
        """When mu == target, RMSE is 0 and R2 is 1.0."""
        target = torch.randn(100, 1)
        mu = target.clone()
        sigma = torch.ones(100, 1)

        metrics = compute_metrics(mu, sigma, target, target_names=["vx"])
        self.assertAlmostEqual(metrics["vx"]["rmse"], 0.0, places=5)
        self.assertAlmostEqual(metrics["vx"]["r2"], 1.0, places=4)
        self.assertEqual(metrics["vx"]["coverage_68"], 100.0)

    def test_calibrated_gaussian_coverage(self):
        """Target drawn from N(mu, sigma^2) has empirical 1-sigma coverage near 68.3%."""
        torch.manual_seed(42)
        N = 10000
        mu = torch.zeros(N, 1)
        sigma = torch.ones(N, 1) * 2.0
        # True values drawn from exact predicted distribution
        target = mu + sigma * torch.randn(N, 1)

        metrics = compute_metrics(mu, sigma, target, target_names=["test_var"])
        # Theoretical is 68.27%, with N=10000 should be within +-1.5%
        self.assertGreater(metrics["test_var"]["coverage_68"], 66.5)
        self.assertLess(metrics["test_var"]["coverage_68"], 70.0)


if __name__ == "__main__":
    unittest.main()
