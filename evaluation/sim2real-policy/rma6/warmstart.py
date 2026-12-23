"""RMA6 warm start: 60-d RMA4 actor -> 76-d phase actor."""
from __future__ import annotations
import torch

OLD_HISTORY = 60 * 25
NEW_HISTORY = 76 * 25
OLD_IN = OLD_HISTORY + 16
NEW_IN = NEW_HISTORY + 16


def expand_first_layer(old_weight: torch.Tensor, old_bias: torch.Tensor | None = None):
    """Copy old 1500 history columns and 16 z columns; zero new 400 columns."""
    w = torch.zeros((old_weight.shape[0], NEW_IN), dtype=old_weight.dtype,
                    device=old_weight.device)
    w[:, :OLD_HISTORY] = old_weight[:, :OLD_HISTORY]
    w[:, NEW_HISTORY:] = old_weight[:, OLD_HISTORY:]
    b = None if old_bias is None else old_bias.clone()
    return w, b
