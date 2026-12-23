"""Trained-in velocity-coupled knee safety layer for 4 calf joints.

Prevents swing-phase knee overspeed coasting past the -2.80 rad joint stop into
hip self-collision by clamping the 4 calf action channels before PD target
computation and before last_action is stored. Extension (dq >= 0) is untouched.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

DEFAULT_CALF_Q: tuple[float, float, float, float] = (-1.44, -1.44, -1.37528, -1.37528)


def clamp_calf_actions(
    a_calf: Tensor,
    q_calf: Tensor,
    dq_calf: Tensor,
    q_def: Tensor,
    scale: float = 0.25,
    v_safe: float = 7.5,
    q_floor: float = -2.42,
    delta_max: float = 0.45,
    k_brake: float = 0.06,
) -> Tensor:
    """Clamp 4 calf action channels when folding (dq < 0); leave extension untouched."""
    q_tgt = q_def + scale * a_calf
    fold_spd = torch.clamp(-dq_calf, min=0.0)
    delta_fold = delta_max * torch.clamp(1.0 - fold_spd / v_safe, min=0.0, max=1.0)
    q_brake = q_calf - delta_fold + k_brake * torch.clamp(fold_spd - v_safe, min=0.0)
    q_lim = torch.clamp(q_brake, min=q_floor)
    q_safe = torch.maximum(q_tgt, q_lim)
    a_clamped = (q_safe - q_def) / scale
    return torch.where(dq_calf < 0.0, a_clamped, a_calf)


class KneeSafety(nn.Module):
    """TorchScript-exportable knee safety module for calf action channels."""

    def __init__(
        self,
        q_def: tuple[float, float, float, float] = DEFAULT_CALF_Q,
        scale: float = 0.25,
        v_safe: float = 7.5,
        q_floor: float = -2.42,
        delta_max: float = 0.45,
        k_brake: float = 0.06,
    ) -> None:
        super().__init__()
        self.register_buffer("q_def", torch.tensor(q_def, dtype=torch.float32).view(1, 4))
        self.scale = float(scale)
        self.v_safe = float(v_safe)
        self.q_floor = float(q_floor)
        self.delta_max = float(delta_max)
        self.k_brake = float(k_brake)

    def forward(self, a_calf: Tensor, q_calf: Tensor, dq_calf: Tensor) -> Tensor:
        return clamp_calf_actions(
            a_calf,
            q_calf,
            dq_calf,
            self.q_def,
            self.scale,
            self.v_safe,
            self.q_floor,
            self.delta_max,
            self.k_brake,
        )
