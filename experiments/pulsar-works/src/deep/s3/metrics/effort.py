"""Mechanical power and cost of transport on a per-phase trace."""

import numpy as np

from deep.s0.physics import GRAVITY_M_S2


def effort_metrics(trace: dict, mass_kg: float) -> dict:
    """Summarize (N, 16) joint effort and (N,) contact-force peaks in SI units."""
    torque_nm = trace["joint_torque_nm"]
    power_w = float(np.maximum(torque_nm * trace["joint_speed_rad_s"], 0).sum(axis=1).mean())
    mean_speed_m_s = float(np.linalg.norm(trace["motion"][:, :2], axis=1).mean())
    has_cot = mean_speed_m_s > 0.5
    return {
        "sum_torque_squared_nm2": float(np.square(torque_nm).sum()),
        "peak_contact_force_n": float(np.max(trace["contact_force_n"])),
        "mean_mechanical_power_w": power_w,
        "cot": power_w / (mass_kg * GRAVITY_M_S2 * mean_speed_m_s) if has_cot else None,
    }
