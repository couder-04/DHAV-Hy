"""RMA6 phase-aware drift/symmetry rewards and weight ramp."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class RMA6RewardConfig:
    lateral: float = -1.0
    heading: float = -0.5
    grf_symmetry: float = -0.5
    phase_contact: float = 0.1
    cross_track_v: float = 2.5
    ramp_iters: int = 300
    ramp_start: float = 0.1


class RewardRamp:
    def __init__(self, cfg: RMA6RewardConfig | None = None):
        self.cfg = cfg or RMA6RewardConfig()
        self.success = 0

    def update(self, success: bool) -> float:
        if success:
            self.success += 1
        return self.cfg.ramp_start + (1.0 - self.cfg.ramp_start) * min(
            1.0, self.success / self.cfg.ramp_iters)


def compute(cfg: RMA6RewardConfig, cmd, lateral, heading_err,
            grf_left, grf_right, contact, phase, duty=0.55):
    terms = {}
    v = float(abs(cmd[0]))
    terms["lateral"] = cfg.lateral * float(lateral) if v > cfg.cross_track_v else 0.0
    terms["heading"] = cfg.heading * float(heading_err) ** 2
    terms["grf_symmetry"] = cfg.grf_symmetry * abs(float(grf_left) - float(grf_right))
    c = np.asarray(contact, float).reshape(4) > 0.5
    p = np.asarray(contact, float)
    # diagonal contact schedule: FL/RR stance together, FR/RL together
    want = np.array([((phase) % (2 * np.pi)) < 2 * np.pi * duty,
                     (((phase + np.pi) % (2 * np.pi)) < 2 * np.pi * duty),
                     (((phase + np.pi) % (2 * np.pi)) < 2 * np.pi * duty),
                     ((phase) % (2 * np.pi)) < 2 * np.pi * duty])
    terms["phase_contact"] = cfg.phase_contact * float((c == want).mean())
    return terms
