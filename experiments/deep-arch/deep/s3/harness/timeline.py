"""Phase boundaries and time-dependent S3 stick commands."""

from dataclasses import dataclass
from enum import IntEnum
from math import ceil

from deep.s3.harness.command_wrapper import ramp
from deep.s3.harness.grid import Cell


class Phase(IntEnum):
    """Stable numeric trace labels."""

    STAND = 0
    RUN_UP = 1
    HOLD = 2
    TEST = 3
    STOP_RAMP = 4
    STANDSTILL = 5


@dataclass(frozen=True)
class Timing:
    """Seconds and SI rates for the shared S3 timeline."""

    period_s: float = 0.02
    stand_s: float = 1
    hold_s: float = 3
    ramp_m_s2: float = 2
    standstill_s: float = 10
    test_tail_s: float = 0.2
    stop_speed_m_s: float = 0.05
    brake_wait_s: float = 15
    patch_wait_s: float = 10
    push_offset_s: float = 1
    push_duration_s: float = 0.2
    push_observation_s: float = 4


DEFAULT_TIMING = Timing()


@dataclass(frozen=True)
class Stick:
    """One tagged stick sample."""

    phase: Phase
    speed_m_s: float = 0
    yaw_rad_s: float = 0


class Timeline:
    """Run a script using measured speed and seam crossing as transition signals."""

    def __init__(
        self, cell: Cell, maximum_speed_m_s: float, timing: Timing = DEFAULT_TIMING
    ) -> None:
        self.cell, self.timing = cell, timing
        self.target_speed_m_s = min(6, maximum_speed_m_s)
        if cell.speed_up_target_m_s is not None:
            # D109 Q21: a T8c line with its own (9-11 m/s) target.
            self.target_speed_m_s = cell.speed_up_target_m_s
        self.run_up_end_s = timing.stand_s + abs(cell.speed_m_s) / timing.ramp_m_s2
        self.test_start_s = self.run_up_end_s + timing.hold_s
        self.test_end_s: float | None = None
        self._tail_command: Stick | None = None
        self.crossed_s: float | None = None
        self.stop_timeout = False
        self.patch_timeout = False

    @property
    def stop_initial_m_s(self) -> float:
        """Return the commanded speed at the end of the test."""
        if self.cell.test == "T8a":
            return self.cell.reverse_target_m_s
        if self.cell.test == "T8c":
            return self.target_speed_m_s
        return 0.0 if self.cell.test == "T2" else self.cell.speed_m_s

    @property
    def maximum_duration_s(self) -> float:
        """Return a conservative evaluator duration including time-triggered fallbacks."""
        timing = self.timing
        return (
            self.test_start_s
            + max(timing.brake_wait_s + 4, timing.patch_wait_s + 4, 8)
            + abs(self.stop_initial_m_s) / timing.ramp_m_s2
            + timing.test_tail_s
            + timing.standstill_s
            + 1
        )

    def tick(
        self, time_s: float, actual_speed_m_s: float, patch_crossed: bool = False
    ) -> Stick | None:
        """Return the tagged stick sample or None after the standstill."""
        timing = self.timing
        if time_s < timing.stand_s - 1e-9:
            return Stick(Phase.STAND)
        if time_s < self.run_up_end_s - 1e-9:
            speed = ramp(0, self.cell.speed_m_s, timing.ramp_m_s2, time_s - timing.stand_s)
            return Stick(Phase.RUN_UP, speed)
        if time_s < self.test_start_s - 1e-9:
            return Stick(Phase.HOLD, self.cell.speed_m_s)
        if self.test_end_s is None:
            command, done = self._test(time_s, actual_speed_m_s, patch_crossed)
            if not done:
                return command
            self.test_end_s = time_s
            if self.cell.test in {"T2", "T3", "T8c", "T8d"}:
                self.test_end_s += timing.test_tail_s
                if self.cell.test in {"T2", "T8c"}:
                    self.test_end_s += timing.period_s
                self._tail_command = Stick(Phase.TEST, self.stop_initial_m_s)
        if self._tail_command is not None and time_s < self.test_end_s - 1e-9:
            return self._tail_command
        return self._stop(time_s - self.test_end_s)

    def expected_ticks(self) -> dict[Phase, int]:
        """Return the tick counts implied by the script and measured transitions."""
        if self.test_end_s is None:
            raise ValueError("rollout ended before the test action completed")
        timing = self.timing
        standstill_start_s = self.test_end_s + abs(self.stop_initial_m_s) / timing.ramp_m_s2
        boundaries_s = (
            0,
            timing.stand_s,
            self.run_up_end_s,
            self.test_start_s,
            self.test_end_s,
            standstill_start_s,
            standstill_start_s + timing.standstill_s,
        )
        boundaries = [ceil((time_s - 1e-9) / timing.period_s) for time_s in boundaries_s]
        return {phase: boundaries[phase + 1] - boundaries[phase] for phase in Phase}

    def _stop(self, elapsed_s: float) -> Stick | None:
        timing = self.timing
        stop_elapsed_s = max(0.0, elapsed_s)
        ramp_duration_s = abs(self.stop_initial_m_s) / timing.ramp_m_s2
        if stop_elapsed_s < ramp_duration_s - 1e-9:
            return Stick(
                Phase.STOP_RAMP, ramp(self.stop_initial_m_s, 0, timing.ramp_m_s2, stop_elapsed_s)
            )
        if stop_elapsed_s < ramp_duration_s + timing.standstill_s - 1e-9:
            return Stick(Phase.STANDSTILL)
        return None

    def _test(self, time_s: float, actual_speed_m_s: float, crossed: bool) -> tuple[Stick, bool]:
        cell, timing = self.cell, self.timing
        elapsed_s = time_s - self.test_start_s
        speed, duration_s = cell.speed_m_s, 5.0
        if cell.test == "T2":
            speed = ramp(speed, 0, cell.brake_m_s2, elapsed_s) if cell.brake_m_s2 else 0
            done = elapsed_s > 0 and speed == 0 and actual_speed_m_s < timing.stop_speed_m_s
            self.stop_timeout = not done and elapsed_s >= timing.brake_wait_s
            return Stick(Phase.TEST, speed), done or self.stop_timeout
        if cell.test in {"T3", "T8d"}:
            duration_s = 4
        if cell.test == "T4":
            if crossed and self.crossed_s is None and elapsed_s <= timing.patch_wait_s + 1e-9:
                self.crossed_s = time_s
            self.patch_timeout = self.crossed_s is None and elapsed_s >= timing.patch_wait_s - 1e-9
            done = self.crossed_s is not None and time_s - self.crossed_s >= 4 - 1e-9
            return Stick(Phase.TEST, speed), done or self.patch_timeout
        if cell.test == "T8a":
            speed = ramp(0, cell.reverse_target_m_s, timing.ramp_m_s2, elapsed_s)
            duration_s += abs(cell.reverse_target_m_s) / timing.ramp_m_s2
        if cell.test == "T8b":
            duration_s = timing.push_offset_s + timing.push_duration_s + timing.push_observation_s
        if cell.test == "T8c":
            speed = ramp(speed, self.target_speed_m_s, cell.acceleration_m_s2, elapsed_s)
            duration_s = abs(self.target_speed_m_s - cell.speed_m_s) / cell.acceleration_m_s2
        return Stick(Phase.TEST, speed, cell.yaw_rad_s), elapsed_s >= duration_s - 1e-9
