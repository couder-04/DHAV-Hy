"""Pass-through parts whose formula the design still leaves open (one QUESTION each).

Each keeps its slot in the limiter so the contract and the TorchScript stay
fixed; replacing one later changes numbers, not the layout.
"""

import torch
from torch import Tensor, nn


class ReachableSpeedPassThrough(nn.Module):
    """A5 "cap at reachable speed": no v_max(ground, motors) formula yet, vx_max unchanged."""

    def forward(self, vx_max_m_s: Tensor) -> Tensor:
        """Return ``vx_max_m_s`` (batch,) unchanged."""
        return vx_max_m_s


class TorqueMarginSpeedPassThrough(nn.Module):
    """A6 torque-margin cap: no torque-to-speed-cap formula yet, vx_max unchanged.

    The torque-available bound itself is computed (``TorqueAvailable``) and sent to S4.
    ``TorqueHeadroomSpeedCap`` (D109 Q17) replaces it when ``LimiterConfig.b0`` is set; the
    belief and frame arguments keep the two call-compatible.
    """

    def forward(
        self, vx_max_m_s: Tensor, gauss_mean: Tensor, gauss_sigma: Tensor, frame: Tensor
    ) -> Tensor:
        """Return ``vx_max_m_s`` (batch,) unchanged."""
        return vx_max_m_s


class HeldHorizonCaps(nn.Module):
    """Caps at +0.5 s and +1 s: no ahead-model yet, so the six caps now are held (zero order)."""

    def forward(self, six_caps_now: Tensor) -> tuple[Tensor, Tensor]:
        """Return (caps at +0.5 s, caps at +1 s), each (batch, 6), equal to the caps now."""
        return six_caps_now, six_caps_now


class UnscoredModes(nn.Module):
    """D48 mode scores roll / step / stair: score forms open, all zero for now."""

    def forward(self, reference: Tensor) -> Tensor:
        """Return zeros (batch, 3) shaped like the batch of ``reference`` (batch, ...)."""
        return torch.zeros(reference.shape[0], 3, dtype=reference.dtype, device=reference.device)
