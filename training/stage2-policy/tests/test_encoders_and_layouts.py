"""Tests for Stage 2 History Encoders and Layout Conversions."""

import unittest
import torch
import numpy as np
import sys
from pathlib import Path

STAGE2_ROOT = Path(__file__).resolve().parent.parent
if str(STAGE2_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(STAGE2_ROOT.parent))

from stage2.constants import ONE_STEP_OBS_DIM, NUM_TARGETS
from stage2.models import (
    Stage2Guesser,
    MultiScaleHistoryEncoder,
    SingleScaleHistoryEncoder,
    convert_history_layout,
)


class TestEncodersAndLayouts(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        self.B = 8
        self.T = 50
        self.D = ONE_STEP_OBS_DIM

    def test_layout_conversion_roundtrip(self):
        """Converting step_major -> term_major -> step_major preserves tensor exactly."""
        x_step = torch.randn(self.B, self.T, self.D)
        x_term = convert_history_layout(x_step, "step_major", "term_major", self.T, self.D)
        x_back = convert_history_layout(x_term, "term_major", "step_major", self.T, self.D)

        self.assertEqual(x_term.shape, (self.B, self.D, self.T))
        self.assertTrue(torch.allclose(x_step, x_back, atol=1e-6))

    def test_2d_and_3d_layout_equivalence(self):
        """2D flattened and 3D tensor layouts produce identical forward pass outputs."""
        model = Stage2Guesser(mode="multiscale", history_len=self.T)
        model.eval()

        x_3d = torch.randn(self.B, self.T, self.D)
        x_2d = x_3d.reshape(self.B, self.T * self.D)

        with torch.no_grad():
            mu_3d, sig_3d, _ = model(x_3d, layout="step_major")
            mu_2d, sig_2d, _ = model(x_2d, layout="step_major")

        self.assertTrue(torch.allclose(mu_3d, mu_2d, atol=1e-5))
        self.assertTrue(torch.allclose(sig_3d, sig_2d, atol=1e-5))

    def test_multiscale_encoder_feature_shapes(self):
        """MultiScaleHistoryEncoder extracts raw, thinned, and moment features correctly."""
        encoder = MultiScaleHistoryEncoder(obs_dim=self.D, out_dim=256)
        x = torch.randn(self.B, self.T, self.D)
        latent = encoder(x)
        self.assertEqual(latent.shape, (self.B, 256))

    def test_singlescale_depths(self):
        """SingleScaleHistoryEncoder supports 6, 25, and 50 frames history depths."""
        for depth in (6, 25, 50):
            encoder = SingleScaleHistoryEncoder(history_len=depth, obs_dim=self.D, out_dim=256)
            x = torch.randn(self.B, depth, self.D)
            latent = encoder(x)
            self.assertEqual(latent.shape, (self.B, 256))


if __name__ == "__main__":
    unittest.main()
