"""Metrics and stopping rule for paired DAgger evaluation."""

from dataclasses import dataclass

import torch
from torch import Tensor

from deep.s4.distill.config import DaggerGateConfig


@dataclass(frozen=True)
class GateSlice:
    """First-episode outcomes for one set of matched robot cases."""

    episodes: int
    ticks: int
    falls: int
    self_contacts: int
    leg_hits: int
    invalid_episodes: int
    tracking_mae_m_s: float | None

    @property
    def episode_length_ticks(self) -> float:
        """Mean ticks to episode end or the rollout horizon."""
        return self.ticks / self.episodes


@dataclass(frozen=True, kw_only=True)
class GateTick:
    """One policy tick of outcomes and validity for each evaluated robot."""

    falls: Tensor
    self_contacts: Tensor
    leg_hits: Tensor
    tracking_error_m_s: Tensor
    invalid: Tensor
    done: Tensor
    imitation_error: Tensor | None


class RolloutMetrics:
    """Accumulate per-robot first-episode metrics on the simulator device."""

    def __init__(self, initial_speed_m_s: Tensor) -> None:
        self.active = torch.ones_like(initial_speed_m_s, dtype=torch.bool)
        self.ticks = torch.zeros_like(initial_speed_m_s, dtype=torch.int64)
        self.falls = torch.zeros_like(self.ticks)
        self.self_contacts = torch.zeros_like(self.ticks)
        self.leg_hits = torch.zeros_like(self.ticks)
        self.invalid = torch.zeros_like(self.active)
        self.tracking_error_m_s = torch.zeros_like(initial_speed_m_s)
        self.tracking_ticks = torch.zeros_like(self.ticks)
        self.imitation_squared_error = torch.zeros_like(initial_speed_m_s)
        self.imitation_ticks = torch.zeros_like(self.ticks)

    def add_tick(self, tick: GateTick) -> None:
        """Count the terminating tick and ignore any reset episodes that follow it."""
        speed_valid = torch.isfinite(tick.tracking_error_m_s)
        usable = self.active & speed_valid & ~tick.invalid
        self.ticks += self.active
        self.falls += tick.falls & self.active
        self.self_contacts += tick.self_contacts & self.active
        self.leg_hits += tick.leg_hits & self.active
        self.invalid |= self.active & (~speed_valid | tick.invalid)
        self.tracking_error_m_s += torch.where(usable, tick.tracking_error_m_s, 0.0)
        self.tracking_ticks += usable
        if tick.imitation_error is not None:
            scored = usable & torch.isfinite(tick.imitation_error)
            self.imitation_squared_error += torch.where(scored, tick.imitation_error, 0.0)
            self.imitation_ticks += scored
        self.active &= ~tick.done & speed_valid & ~tick.invalid

    def slice(self, rows: Tensor) -> GateSlice:
        """Summarize a nonempty mask shared with the paired rollout."""
        tracking_ticks = int(self.tracking_ticks[rows].sum())
        return GateSlice(
            episodes=int(rows.sum()),
            ticks=int(self.ticks[rows].sum()),
            falls=int(self.falls[rows].sum()),
            self_contacts=int(self.self_contacts[rows].sum()),
            leg_hits=int(self.leg_hits[rows].sum()),
            invalid_episodes=int(self.invalid[rows].sum()),
            tracking_mae_m_s=(
                float(self.tracking_error_m_s[rows].sum()) / tracking_ticks
                if tracking_ticks
                else None
            ),
        )


def failed_metrics(student: GateSlice, teacher: GateSlice, config: DaggerGateConfig) -> list[str]:
    """Report every failed teacher-relative check in a paired slice."""
    failures = []
    if student.invalid_episodes or teacher.invalid_episodes:
        failures.append("invalid_episode")
    for name in ("falls", "self_contacts", "leg_hits"):
        student_rate = getattr(student, name) / student.ticks
        teacher_rate = getattr(teacher, name) / teacher.ticks
        if student_rate > config.event_rate_ratio * teacher_rate:
            failures.append(name)
    if (
        student.tracking_mae_m_s is None
        or teacher.tracking_mae_m_s is None
        or student.tracking_mae_m_s > teacher.tracking_mae_m_s + config.tracking_tolerance_m_s
    ):
        failures.append("tracking_mae_m_s")
    if student.episode_length_ticks < config.episode_length_ratio * teacher.episode_length_ticks:
        failures.append("episode_length_ticks")
    caps = (
        ("falls", config.max_student_falls),
        ("self_contacts", config.max_student_self_contacts),
    )
    for name, cap in caps:
        if cap is not None and getattr(student, name) > cap:
            failures.append(f"{name}_absolute")
    return failures


class ImitationPlateau:
    """Track rounds without a material improvement over the best holdout error."""

    def __init__(self, config: DaggerGateConfig) -> None:
        self.config = config
        self.best_error: float | None = None
        self.stale_rounds = 0

    def update(self, error: float | None) -> bool:
        """Return whether enough consecutive valid rounds have plateaued."""
        if error is None:
            self.stale_rounds = 0
        elif self.best_error is None or error < self.best_error * (
            1.0 - self.config.imitation_relative_tolerance
        ):
            self.best_error = error
            self.stale_rounds = 0
        else:
            self.stale_rounds += 1
        return self.stale_rounds >= self.config.imitation_plateau_rounds
