"""Shared 33-35 rad/s wheel-speed hardware change physics & braking-curve utilities (v2.9).

Exact free-spin balance from the starter kit's robot constants (dhav1w_constants.py):
    sat * (1 - W_max / v_nl) = frictionloss + b_w * W_max
with sat=14.0 N.m, frictionloss=0.2 N.m, nominal v_nl=45.0 rad/s, nominal b_w=0.03388889.

Supports BOTH physical realizations of the organisers' hardware change (33-35 rad/s actual):
  - 'damp' : keep v_nl=45.0, raise XML wheel viscous damping b_w = (14*(1 - W/45) - 0.2) / W
  - 'vnl'  : keep b_w=0.03388889, lower motor v_nl = W / (1 - (0.2 + 0.03388889*W) / 14)
"""
from __future__ import annotations

from typing import Any

import numpy as np

BASE_V_NL = 45.0
BASE_B_W = 0.03388889
WHEEL_SAT = 14.0
WHEEL_FRIC = 0.2


def wheel_params_for_actual_max(w_max_rad_s: float, mode: str) -> dict[str, float]:
    """Return {'wheel_vnl_scale': float, 'wheel_b_w': float, 'wheel_v_nl': float} for exact w_max_rad_s."""
    w = float(np.clip(w_max_rad_s, 28.0, 44.0))
    if mode == "damp":
        b_w = max(0.005, (WHEEL_SAT * (1.0 - w / BASE_V_NL) - WHEEL_FRIC) / w)
        return dict(wheel_v_nl=BASE_V_NL, wheel_vnl_scale=1.0, wheel_b_w=float(b_w))
    if mode == "vnl":
        v_nl = w / max(1.0 - (WHEEL_FRIC + BASE_B_W * w) / WHEEL_SAT, 0.05)
        return dict(wheel_v_nl=float(v_nl), wheel_vnl_scale=float(v_nl / BASE_V_NL), wheel_b_w=BASE_B_W)
    return dict(wheel_v_nl=BASE_V_NL, wheel_vnl_scale=1.0, wheel_b_w=BASE_B_W)


def sample_wheel_33_35(rng: np.random.Generator, lo: float = 32.0, hi: float = 36.0) -> dict[str, Any]:
    """Sample actual max wheel speed in [lo, hi] rad/s, 50% XML damping / 50% lower v_nl."""
    w_max = float(rng.uniform(lo, hi))
    mode = "damp" if rng.random() < 0.50 else "vnl"
    p = wheel_params_for_actual_max(w_max, mode)
    p["wheel_w_max"] = w_max
    p["wheel_mode"] = mode
    return p


def apply_wheel_damping(model: Any, dof_arr: np.ndarray, wheel_cols: np.ndarray, b_w: float) -> None:
    """Set wheel joint viscous damping on compiled MuJoCo MjModel (true cylindrical wheels)."""
    for c in wheel_cols:
        model.dof_damping[int(dof_arr[int(c)])] = float(b_w)
