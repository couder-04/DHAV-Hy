"""Tests for Differential Wheel Odometry and FIR Stride Notch Filter."""

import unittest
import torch
import numpy as np
import sys
from pathlib import Path

STAGE2_ROOT = Path(__file__).resolve().parent.parent
if str(STAGE2_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(STAGE2_ROOT.parent))

from stage2.constants import ONE_STEP_OBS_DIM
from stage2.guesser_v2 import DifferentialWheelOdometry, Stage2GuesserV2


class TestDifferentialOdometry(unittest.TestCase):

    def setUp(self):
        self.B = 4
        self.T = 50
        self.D = ONE_STEP_OBS_DIM
        self.odom = DifferentialWheelOdometry()

    def test_straight_rolling_zero_yaw_rate(self):
        """When left and right wheels rotate at identical speeds, differential yaw rate is 0."""
        # Joint velocities are in obs[25:41]. FL wheel is idx 28, RL is 36, FR is 32, RR is 40.
        obs = torch.zeros(self.B, self.D)
        # All wheels spinning forward at identical 20 rad/s (scaled by 0.05 = 1.0 in obs)
        obs[:, 25 + 3] = 1.0   # FL
        obs[:, 25 + 11] = 1.0  # RL
        obs[:, 25 + 7] = 1.0   # FR
        obs[:, 25 + 15] = 1.0  # RR

        w_diff, b_g = self.odom(obs)
        self.assertTrue(torch.allclose(w_diff, torch.zeros(self.B), atol=1e-5))

    def test_turning_yaw_rate_direction(self):
        """Right wheels rotating faster than left wheels indicates positive yaw turn rate."""
        obs = torch.zeros(self.B, self.D)
        # Left wheels at 10 rad/s (0.5 scaled), right wheels at 30 rad/s (1.5 scaled)
        obs[:, 25 + 3] = 0.5   # FL
        obs[:, 25 + 11] = 0.5  # RL
        obs[:, 25 + 7] = 1.5   # FR
        obs[:, 25 + 15] = 1.5  # RR

        w_diff, _ = self.odom(obs)
        self.assertTrue((w_diff > 0).all())

    def test_guesser_v2_forward_pass(self):
        """Stage2GuesserV2 accepts history tensors and outputs mu and sigma for all 18 targets."""
        guesser = Stage2GuesserV2(history_len=self.T)
        x = torch.randn(self.B, self.T, self.D)
        mu, sigma, log_sigma, aux = guesser(x)

        self.assertEqual(mu.shape, (self.B, 18))
        self.assertEqual(sigma.shape, (self.B, 18))
        self.assertTrue(torch.isfinite(mu).all())
        self.assertTrue((sigma > 0).all())
        self.assertIn("wz_wheel", aux)


if __name__ == "__main__":
    unittest.main()
