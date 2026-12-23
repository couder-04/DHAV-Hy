"""RMA6 gait sets and CPG reference."""
from __future__ import annotations
from dataclasses import dataclass
import math
from .phase import LEG_ORDER

GAIT_OFFSETS = {
    "TROT": {"FL": 0.0, "RR": 0.0, "FR": math.pi, "RL": math.pi},
    "PACE": {"FL": 0.0, "RL": 0.0, "FR": math.pi, "RR": math.pi},
    "BOUND": {"FL": 0.0, "FR": 0.0, "RL": math.pi, "RR": math.pi},
    "GALLOP": {"FL": 0.0, "FR": math.pi / 2, "RL": math.pi, "RR": 3 * math.pi / 2},
}


@dataclass(frozen=True)
class CPGConfig:
    frequency: float = 2.0
    duty: float = 0.55
    amp_thigh: float = 0.15
    amp_calf: float = 0.10
    calf_lag: float = 0.20
    knee_speed: float = 9.51575
    thigh_speed: float = 19.0315


def amplitude_ok(cfg: CPGConfig) -> bool:
    return (2 * math.pi * cfg.frequency * cfg.amp_calf <= 0.85 * cfg.knee_speed
            and 2 * math.pi * cfg.frequency * cfg.amp_thigh <= 0.85 * cfg.thigh_speed)


def reference(phase: float, gait: str, cfg: CPGConfig) -> dict:
    off = GAIT_OFFSETS[gait]
    return {
        leg: {
            "thigh": cfg.amp_thigh * math.sin(phase + off[leg]),
            "calf": cfg.amp_calf * math.sin(phase + off[leg] + cfg.calf_lag),
        }
        for leg in LEG_ORDER
    }
