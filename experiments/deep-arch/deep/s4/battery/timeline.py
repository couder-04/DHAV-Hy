"""A piecewise-constant command schedule on the S3 timeline (stand, test, stop ramp, standstill)."""

from collections.abc import Sequence

from deep.s3.harness.command_wrapper import ramp
from deep.s3.harness.grid import Cell
from deep.s3.harness.timeline import Phase, Stick, Timeline, Timing
from deep.s4.battery.config import CommandSegment


class ScheduledTimeline(Timeline):
    """Stand, then the command segments as the TEST phase, then the S3 stop and standstill.

    The S3 run-up and hold phases have zero length: the schedule starts at
    ``timing.stand_s``. ``command_ramp_m_s2`` None steps the stick to each
    segment; otherwise vx and vy ramp from the previous segment's values.
    """

    def __init__(
        self,
        cell: Cell,
        segments: Sequence[CommandSegment],
        timing: Timing,
        *,
        command_ramp_m_s2: float | None,
    ) -> None:
        super().__init__(cell, float("inf"), timing)
        if not segments:
            raise ValueError("a scheduled timeline needs at least one segment")
        self.segments = tuple(segments)
        self.command_ramp_m_s2 = command_ramp_m_s2
        self.run_up_end_s = self.test_start_s = timing.stand_s
        self.schedule_s = float(sum(segment.duration_s for segment in self.segments))

    @property
    def stop_initial_m_s(self) -> float:
        """Return the last segment's vx, where the stop ramp starts."""
        return self.segments[-1].vx_m_s

    @property
    def maximum_duration_s(self) -> float:
        """Return the scripted duration plus one second of margin."""
        timing = self.timing
        return (
            self.test_start_s
            + self.schedule_s
            + abs(self.stop_initial_m_s) / timing.ramp_m_s2
            + timing.standstill_s
            + 1
        )

    def command_vector_at(self, elapsed_s: float) -> tuple[float, float, float]:
        """Return ``(vx_m_s, vy_m_s, yaw_rad_s)`` at ``elapsed_s`` after schedule start."""
        start_s, previous_vx_m_s, previous_vy_m_s = 0.0, 0.0, 0.0
        for index, segment in enumerate(self.segments):
            if elapsed_s < start_s + segment.duration_s - 1e-9 or index == len(self.segments) - 1:
                vx_m_s = segment.vx_m_s
                vy_m_s = segment.vy_m_s
                if self.command_ramp_m_s2 is not None:
                    local_s = elapsed_s - start_s
                    vx_m_s = ramp(previous_vx_m_s, segment.vx_m_s, self.command_ramp_m_s2, local_s)
                    vy_m_s = ramp(previous_vy_m_s, segment.vy_m_s, self.command_ramp_m_s2, local_s)
                return vx_m_s, vy_m_s, segment.yaw_rad_s
            start_s += segment.duration_s
            previous_vx_m_s = segment.vx_m_s
            previous_vy_m_s = segment.vy_m_s
        raise AssertionError("unreachable: the last segment always returns")

    def command_at(self, elapsed_s: float) -> tuple[float, float]:
        """Return (vx m/s, yaw rad/s) at ``elapsed_s`` after the schedule start."""
        vx_m_s, _, yaw_rad_s = self.command_vector_at(elapsed_s)
        return vx_m_s, yaw_rad_s

    def _test(self, time_s: float, actual_speed_m_s: float, crossed: bool) -> tuple[Stick, bool]:
        elapsed_s = time_s - self.test_start_s
        vx_m_s, yaw_rad_s = self.command_at(elapsed_s)
        return Stick(Phase.TEST, vx_m_s, yaw_rad_s), elapsed_s >= self.schedule_s - 1e-9
