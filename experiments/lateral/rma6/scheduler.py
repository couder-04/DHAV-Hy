"""RMA6 hysteresis scheduler, stall detector, and STEP gate."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import math


class Mode(str, Enum):
    STAND = "STAND"
    ROLL = "ROLL"
    TROT_ROLL = "TROT_ROLL"
    GALLOP = "GALLOP"
    STEP = "STEP"


@dataclass
class SchedulerConfig:
    stand_exit: float = 0.15
    roll_enter: float = 0.20
    trot_enter: float = 2.50
    trot_exit: float = 2.30
    gallop_enter: float = 4.00
    gallop_exit: float = 3.80
    yaw_stand: float = 0.10
    speed_cap_step: float = 1.5


class Scheduler:
    def __init__(self, cfg: SchedulerConfig | None = None):
        self.cfg = cfg or SchedulerConfig()
        self.mode = Mode.STAND

    def reset(self):
        self.mode = Mode.STAND

    def update(self, cmd, terrain: str | None = None, step_request: bool = False):
        vx, vy, wz = (float(x) for x in cmd[:3])
        speed = max(abs(vx), abs(vy))
        terrain = (terrain or "").lower()
        if step_request or terrain in ("stairs", "uneven"):
            self.mode = Mode.STEP
        elif speed > (self.cfg.gallop_enter if self.mode != Mode.GALLOP else self.cfg.gallop_exit):
            self.mode = Mode.GALLOP
        elif speed > (self.cfg.trot_enter if self.mode not in (Mode.TROT_ROLL, Mode.GALLOP) else self.cfg.trot_exit):
            self.mode = Mode.TROT_ROLL
        elif speed <= self.cfg.stand_exit and abs(wz) <= self.cfg.yaw_stand:
            self.mode = Mode.STAND
        elif speed > self.cfg.roll_enter:
            self.mode = Mode.ROLL
        return self.mode


@dataclass
class StallDetector:
    window_s: float = 1.0
    epsilon_m: float = 0.05
    last_progress: float | None = None
    last_t: float = 0.0

    def reset(self):
        self.last_progress = None
        self.last_t = 0.0

    def update(self, t: float, progress: float, cmd_speed: float) -> bool:
        if self.last_progress is None or t - self.last_t >= self.window_s:
            stalled = (self.last_progress is not None and cmd_speed > 0.2
                       and progress - self.last_progress < self.epsilon_m)
            self.last_progress = float(progress)
            self.last_t = float(t)
            return bool(stalled)
        return False
