"""Named battery scenarios: D77 commands, D101 long run, 30 Nov organiser set, and wheel_cap."""

from dataclasses import dataclass, replace

import numpy as np

from deep.s3.harness.grid import Cell, delayed
from deep.s4.battery.config import (
    HIGH_COMMAND_START_M_S,
    LONG_RUN_DURATION_S,
    WHEEL_CAP_SET,
    BatteryConfig,
    CommandSegment,
    PushSpec,
    WheelCapModel,
    WorldSettings,
)

# Organisers' feedback on c787840, 30 Nov 2026
# (design/sources/organiser_feedback_dark_pushed_2026-11-30.md).
ORGANISER_SET = "organiser_2026_11_30"
ORGANISER_FLAT_COMMANDS_M_S = tuple(float(speed) for speed in range(1, 12))  # vx 1 ... 11
ORGANISER_RAMP_SLOPES_DEG = (15.0, 25.0)
ORGANISER_RAMP_COMMANDS_M_S = (0.0, 6.0, 11.0, -1.0)  # standstill, +6, +11, reverse -1
ORGANISER_PUSH_SPEED_M_S = 5.0
ORGANISER_PAYLOAD_KG = 10.0
ORGANISER_PAYLOAD_OFFSET_M = (0.05, 0.05, 0.10)  # COM offset +5, +5, +10 cm


@dataclass(frozen=True, kw_only=True)
class Scenario:
    """One scripted battery run: commands, ground slope, payload, push and optional wheel cap.

    ``payload_offset_m`` is the payload position in the base frame (x, y, z),
    the collection world's ``payload_x``, ``payload_y``, ``payload_z``.
    """

    name: str
    scenario_set: str
    kind: str
    segments: tuple[CommandSegment, ...]
    slope_deg: float = 0.0
    payload_kg: float = 0.0
    payload_offset_m: tuple[float, float, float] | None = None
    push: PushSpec | None = None
    later_pushes: tuple[PushSpec, ...] = ()  # D109 Q28: further pushes after ``push``
    wheel_speed_cap_rad_s: float | None = None
    wheel_cap_model: WheelCapModel | None = None

    @property
    def command_m_s(self) -> float:
        """Return the first segment's forward command (the scenario's nominal command)."""
        return self.segments[0].vx_m_s

    @property
    def duration_s(self) -> float:
        """Return the scripted command time in seconds."""
        return float(sum(segment.duration_s for segment in self.segments))

    def cell(self, world: WorldSettings) -> Cell:
        """Return the S3 harness cell (world settings) of this scenario.

        The test code starts with "B" so no S3 test-specific script applies;
        all scenarios of one set share the test code, hence the paired seeds.
        """
        cell = Cell(
            test=f"B:{self.scenario_set}",
            axis=self.name,
            speed_m_s=self.command_m_s,
            grip=world.grip,
            slope_deg=self.slope_deg,
            payload_kg=self.payload_kg,
        )
        return delayed(cell, world.delay_level)

    def world_overrides(self) -> dict[str, float]:
        """Return collection world values that the S3 cell cannot express."""
        if self.payload_offset_m is None:
            return {}
        return dict(
            zip(("payload_x", "payload_y", "payload_z"), self.payload_offset_m, strict=True)
        )


def _constant(name: str, scenario_set: str, kind: str, command: tuple[float, float]) -> Scenario:
    vx_m_s, duration_s = command
    segment = CommandSegment(duration_s=duration_s, vx_m_s=vx_m_s)
    return Scenario(name=name, scenario_set=scenario_set, kind=kind, segments=(segment,))


def repeated_segments(
    pattern: tuple[CommandSegment, ...], total_duration_s: float
) -> tuple[CommandSegment, ...]:
    """Repeat ``pattern`` to fill ``total_duration_s`` seconds."""
    if not pattern:
        raise ValueError("long_run_pattern needs at least one segment")
    segments: list[CommandSegment] = []
    remaining_s = total_duration_s
    while remaining_s > 1e-9:
        for segment in pattern:
            if remaining_s <= 1e-9:
                break
            duration_s = min(segment.duration_s, remaining_s)
            segments.append(replace(segment, duration_s=duration_s))
            remaining_s -= duration_s
    return tuple(segments)


def both_pushes_specs(
    pushes: tuple[PushSpec, ...], gap_s: float, duration_s: float
) -> tuple[PushSpec, tuple[PushSpec, ...]]:
    """Return ``(first_push, later_pushes)`` spaced ``gap_s`` apart within ``duration_s``."""
    first, *others = pushes
    later = tuple(
        replace(
            push,
            start_after_command_s=first.start_after_command_s + (index + 1) * gap_s,
        )
        for index, push in enumerate(others)
    )
    end_s = later[-1].start_after_command_s + later[-1].duration_s
    if end_s > duration_s:
        raise ValueError(f"the both-pushes run ends at {end_s} s, after the {duration_s} s command")
    return first, later


def high_commands_m_s(vx_max_m_s: float, step_m_s: float) -> tuple[float, ...]:
    """Return 6 m/s ... vx_max in ``step_m_s`` steps, vx_max always included (D77)."""
    if vx_max_m_s < HIGH_COMMAND_START_M_S:
        return ()
    commands = np.arange(HIGH_COMMAND_START_M_S, vx_max_m_s + 1e-9, step_m_s)
    values = [round(float(value), 6) for value in commands]
    if values[-1] < vx_max_m_s - 1e-9:
        values.append(float(vx_max_m_s))
    return tuple(values)


def d77_scenarios(config: BatteryConfig, vx_max_m_s: float) -> list[Scenario]:
    """Return the band tracking runs and the high-command speed runs (D77)."""
    settings = config.d77
    duration_s = settings.command_duration_s
    bands = [
        _constant(f"d77/band_vx_{vx:+g}", "d77", "band", (vx, duration_s))
        for vx in settings.band_commands_m_s
    ]
    high = [
        _constant(f"d77/high_vx_{vx:+g}", "d77", "high", (vx, duration_s))
        for vx in high_commands_m_s(vx_max_m_s, settings.high_command_step_m_s)
    ]
    return bands + high


def long_run_scenario(config: BatteryConfig) -> Scenario:
    """Repeat the configured command pattern to fill the D101 5-minute run."""
    return Scenario(
        name="long_run/5_minutes",
        scenario_set="long_run",
        kind="long_run",
        segments=repeated_segments(config.d77.long_run_pattern, LONG_RUN_DURATION_S),
    )


def organiser_scenarios(config: BatteryConfig) -> list[Scenario]:
    """Return every scenario of the organisers' 30 Nov feedback (``organiser_2026_11_30``)."""
    duration_s = config.organiser.command_duration_s
    flat = [
        _constant(f"{ORGANISER_SET}/flat_vx_{vx:+g}", ORGANISER_SET, "flat", (vx, duration_s))
        for vx in ORGANISER_FLAT_COMMANDS_M_S
    ]
    ramps = [
        replace(
            _constant(
                f"{ORGANISER_SET}/ramp_{slope:g}deg_vx_{vx:+g}",
                ORGANISER_SET,
                "ramp",
                (vx, duration_s),
            ),
            slope_deg=slope,
        )
        for slope in ORGANISER_RAMP_SLOPES_DEG
        for vx in ORGANISER_RAMP_COMMANDS_M_S
    ]
    pushes = [
        replace(
            _constant(
                f"{ORGANISER_SET}/push_{index}_{push.force_n:g}N_{push.direction}",
                ORGANISER_SET,
                "push",
                (ORGANISER_PUSH_SPEED_M_S, duration_s),
            ),
            push=push,
        )
        for index, push in enumerate(config.organiser.pushes)
    ]
    if config.organiser.add_both_pushes_run and len(config.organiser.pushes) > 1:
        first, later = both_pushes_specs(
            config.organiser.pushes, config.organiser.both_pushes_gap_s, duration_s
        )
        pushes.append(
            replace(
                _constant(
                    f"{ORGANISER_SET}/push_both_{config.organiser.both_pushes_gap_s:g}s_apart",
                    ORGANISER_SET,
                    "push",
                    (ORGANISER_PUSH_SPEED_M_S, duration_s),
                ),
                push=first,
                later_pushes=later,
            )
        )
    payload = [
        replace(
            _constant(
                f"{ORGANISER_SET}/payload_{ORGANISER_PAYLOAD_KG:g}kg_vx_{vx:+g}",
                ORGANISER_SET,
                "payload",
                (vx, duration_s),
            ),
            payload_kg=ORGANISER_PAYLOAD_KG,
            payload_offset_m=ORGANISER_PAYLOAD_OFFSET_M,
        )
        for vx in ORGANISER_FLAT_COMMANDS_M_S
    ]
    return flat + ramps + pushes + payload


def battery_scenarios(config: BatteryConfig, vx_max_m_s: float) -> list[Scenario]:
    """Return the scenarios of every configured set, names unique."""
    # Imported here: wheel_cap_scenarios builds on helpers from this module (import cycle).
    from deep.s4.battery.wheel_cap_scenarios import wheel_cap_scenarios  # noqa: PLC0415

    scenarios: list[Scenario] = []
    if "d77" in config.scenario_sets:
        scenarios += d77_scenarios(config, vx_max_m_s)
    if "long_run" in config.scenario_sets:
        scenarios.append(long_run_scenario(config))
    if ORGANISER_SET in config.scenario_sets:
        scenarios += organiser_scenarios(config)
    if WHEEL_CAP_SET in config.scenario_sets:
        scenarios += wheel_cap_scenarios(config)
    names = [scenario.name for scenario in scenarios]
    if len(names) != len(set(names)):
        raise ValueError("battery scenario names must be unique")
    return scenarios
