"""RMA6 76-d observation: old 60 + phase clock 8 + gait params 8."""
from __future__ import annotations
import math
import numpy as np

OLD_WIDTHS = (3, 3, 3, 16, 16, 16, 3)
PHASE_WIDTH = 8
GAIT_WIDTH = 8
FRAME_DIM = sum(OLD_WIDTHS) + PHASE_WIDTH + GAIT_WIDTH
HISTORY = 25
PHASE_OFFSETS = {"FL": 0.0, "RR": 0.0, "FR": math.pi, "RL": math.pi}
LEG_ORDER = ("FL", "FR", "RL", "RR")
GAIT_MODES = ("STAND", "ROLL", "TROT_ROLL", "GALLOP", "STEP")


def phase_clock(phase: float, offsets: dict | None = None) -> np.ndarray:
    off = offsets or PHASE_OFFSETS
    out = []
    for leg in LEG_ORDER:
        a = float(phase) + float(off[leg])
        out.extend((math.sin(a), math.cos(a)))
    return np.asarray(out, dtype=np.float32)


def gait_params(frequency: float, duty: float, swing_height: float,
                mode="TROT_ROLL") -> np.ndarray:
    idx = GAIT_MODES.index(mode) if isinstance(mode, str) else int(mode)
    onehot = np.zeros(5, dtype=np.float32)
    onehot[idx] = 1.0
    return np.asarray([float(frequency) / 4.0, float(duty),
                       float(swing_height) / 0.15, *onehot], dtype=np.float32)


def build_frame(old60, phase: float, f: float, duty: float,
                swing_height: float, mode="TROT_ROLL") -> np.ndarray:
    old = np.asarray(old60, dtype=np.float32).reshape(60)
    frame = np.concatenate((old, phase_clock(phase),
                            gait_params(f, duty, swing_height, mode)))
    assert frame.shape == (FRAME_DIM,)
    return frame


def mirror_frame(frame) -> np.ndarray:
    f = np.asarray(frame, dtype=np.float32).reshape(FRAME_DIM).copy()
    # old command: vx, -vy, -wz
    f[0:3] *= np.array([1.0, -1.0, -1.0], dtype=np.float32)
    # base ang vel: -x, y, -z
    f[3:6] *= np.array([-1.0, 1.0, -1.0], dtype=np.float32)
    # gravity: x, -y, z
    f[6:9] *= np.array([1.0, -1.0, 1.0], dtype=np.float32)
    # joint vectors: swap FL<->FR, RL<->RR; negate hips
    def mirror_joints(v):
        a = v.reshape(4, 4)[[1, 0, 3, 2]].copy()
        a[:, 0] *= -1.0
        return a.reshape(-1)
    f[9:25] = mirror_joints(f[9:25])
    f[25:41] = mirror_joints(f[25:41])
    f[41:57] = mirror_joints(f[41:57])
    # pose: height, pitch, -roll
    f[57:60] *= np.array([1.0, 1.0, -1.0], dtype=np.float32)
    # phase: swap legs, negate sin
    p = f[60:68].reshape(4, 2)[[1, 0, 3, 2]].copy()
    p[:, 0] *= -1.0
    f[60:68] = p.reshape(-1)
    # gait params unchanged
    return f


def history_term_major(frames) -> np.ndarray:
    a = np.asarray(frames, dtype=np.float32)
    assert a.shape[-1] == FRAME_DIM
    return a.T.reshape(-1).astype(np.float32)
