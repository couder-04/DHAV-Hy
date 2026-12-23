"""RMA6 mirror loss helpers."""
from __future__ import annotations
import numpy as np
from .phase import mirror_frame


def mirror_action(action):
    a = np.asarray(action, dtype=np.float32).reshape(16).copy()
    m = a.reshape(4, 4)[[1, 0, 3, 2]].copy()
    m[:, 0] *= -1.0
    return m.reshape(-1)


def mirror_consistency_loss(frame, action, mirrored_frame, mirrored_action):
    return float(np.mean((mirror_frame(frame) - np.asarray(mirrored_frame)) ** 2)
                 + np.mean((mirror_action(action) - np.asarray(mirrored_action)) ** 2))
