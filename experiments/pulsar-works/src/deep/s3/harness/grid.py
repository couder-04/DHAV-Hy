"""Sweep cells, easy-to-hard lines, and paired sensor-noise seeds."""

import json
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from itertools import product

FLAGSHIP = "dark_62d9c6a"
SPEEDS_M_S = (2, 4, 6, 8)
LEG_DELAYS_MS = (0, 20, 40, 60)
OBSERVATION_DELAYS_MS = (0, 10, 20, 40)
DELAY_LEVELS = ("zero", "nominal")
BRAKE_SPEEDS_M_S = (4, 6, 8)
GRIP_DROP_SPEEDS_M_S = (4, 6, 8)


@dataclass(frozen=True, kw_only=True)
class ExtraScenarios:
    """Organiser scenario lines beyond the v6 families (D109 Q12); empty = none.

    ``standstill_slopes_deg`` adds one T1 standstill line (speed 0) over these
    uphill slopes; ``reverse_slopes_deg`` one T8a line reversing to
    ``reverse_target_m_s`` over these slopes; ``payload_speeds_m_s`` one T1
    line over these speeds with ``payload_kg`` at ``payload_offset_m``
    (x, y, z in the base frame, m); ``speed_up_targets_m_s`` T8c lines that
    speed up from each T8c start speed to these targets (m/s).
    """

    standstill_slopes_deg: tuple[float, ...] = ()
    reverse_slopes_deg: tuple[float, ...] = ()
    reverse_target_m_s: float = -1.0
    payload_speeds_m_s: tuple[float, ...] = ()
    payload_kg: float = 10.0
    payload_offset_m: tuple[float, float, float] = (0.05, 0.05, 0.10)
    speed_up_targets_m_s: tuple[float, ...] = ()


@dataclass(frozen=True, kw_only=True)
class GridSpeeds:
    """Speed values, in m/s, of the line families that sweep or repeat over speed.

    The defaults are the v6 grid. ``shared_m_s`` feeds T1 (hold, delay and
    the transposed grip-speed lines), T3 and the moving T8b pushes;
    ``brake_m_s`` feeds T2; ``grip_drop_m_s`` feeds the flagship T4;
    ``delay_gain_m_s`` T5, ``speed_up_start_m_s`` T8c and ``rollover_m_s``
    T8d. ``scenarios`` adds the extra organiser lines (none by default).
    """

    shared_m_s: tuple[float, ...] = SPEEDS_M_S
    brake_m_s: tuple[float, ...] = BRAKE_SPEEDS_M_S
    grip_drop_m_s: tuple[float, ...] = GRIP_DROP_SPEEDS_M_S
    delay_gain_m_s: tuple[float, ...] = (4, 7)
    speed_up_start_m_s: tuple[float, ...] = (0, 2)
    rollover_m_s: tuple[float, ...] = (3, 5)
    scenarios: ExtraScenarios = field(default_factory=ExtraScenarios)

    @property
    def is_default(self) -> bool:
        """Return whether these are the v6 speeds (plan hash unchanged)."""
        return self == GridSpeeds()

    def plan_record(self) -> dict:
        """Return the plan.json entry: the three M0 fields, plus D109 fields only when set.

        Runs planned before D109 with custom speeds keep their plan hash.
        """
        values = asdict(self)
        defaults = asdict(GridSpeeds())
        return {
            name: value
            for name, value in values.items()
            if name in M0_SPEED_FIELDS or value != defaults[name]
        }


DEFAULT_GRID_SPEEDS = GridSpeeds()


@dataclass(frozen=True, kw_only=True)
class Cell:
    """One physical configuration and scripted stick action."""

    test: str
    axis: str
    speed_m_s: float
    grip: float = 0.8
    slope_deg: float = 0
    payload_kg: float = 0
    delay_level: str = "nominal"
    leg_delay_ms: float = 20
    wheel_delay_ms: float = 10
    observation_delay_ms: float = 10
    brake_m_s2: float = 0
    yaw_rad_s: float = 0
    grip_drop_fraction: float = 0
    leg_kp: float = 1
    push_delta_m_s: float = 0
    push_direction: str = ""
    acceleration_m_s2: float = 0
    reverse_target_m_s: float = 0
    # D109 extensions: None keeps the v6 cell (and its identifier and plan hash).
    payload_offset_m: tuple[float, float, float] | None = None
    speed_up_target_m_s: float | None = None

    def record(self) -> dict:
        """Return the cell as a dict without unset D109 extension fields (v6 layout)."""
        values = asdict(self)
        for name in EXTENSION_FIELDS:
            if values[name] is None:
                del values[name]
        return values

    @property
    def identifier(self) -> str:
        """Return a stable ID that distinguishes the nominal factorial copies."""
        payload = json.dumps(self.record(), sort_keys=True).encode()
        return f"{self.test}-{sha256(payload).hexdigest()[:24]}"


EXTENSION_FIELDS = ("payload_offset_m", "speed_up_target_m_s")
M0_SPEED_FIELDS = ("shared_m_s", "brake_m_s", "grip_drop_m_s")


def paired_seed(test: str, seed_index: int, base_seed: int = 313) -> int:
    """Return one seed shared by all cells and policies in a test."""
    return int.from_bytes(sha256(f"{base_seed}:{test}:{seed_index}".encode()).digest()[:4])


def delayed(cell: Cell, delay_level: str) -> Cell:
    """Apply a fixed delay level independently of cell settings."""
    if delay_level == "zero":
        return replace(
            cell,
            delay_level=delay_level,
            leg_delay_ms=0,
            wheel_delay_ms=0,
            observation_delay_ms=0,
        )
    return cell


def _hold_lines(speeds: GridSpeeds) -> list[tuple[Cell, ...]]:
    lines = []
    for speed_m_s, delay_level in product(speeds.shared_m_s, DELAY_LEVELS):
        axes = (
            ("grip", (1.6, 0.8, 0.4, 0.2, 0.1, 0.04)),
            ("uphill", (0, 8, 15)),
            ("downhill", (0, -8, -15)),
            ("payload_kg", (0, 5, 10, 20)),
        )
        for axis, values in axes:
            field = "slope_deg" if axis in {"uphill", "downhill"} else axis
            lines.append(
                tuple(delayed(_hold_cell(field, value, speed_m_s), delay_level) for value in values)
            )
    for speed_m_s, leg_delay_ms in product(speeds.shared_m_s, LEG_DELAYS_MS):
        lines.append(
            tuple(
                Cell(
                    test="T1",
                    axis="delay",
                    speed_m_s=speed_m_s,
                    delay_level="grid",
                    leg_delay_ms=leg_delay_ms,
                    wheel_delay_ms=leg_delay_ms / 2,
                    observation_delay_ms=observation_delay_ms,
                )
                for observation_delay_ms in OBSERVATION_DELAYS_MS
            )
        )
    return lines


def _hold_cell(field: str, value: float, speed_m_s: float) -> Cell:
    return Cell(
        test="T1",
        axis=field,
        speed_m_s=speed_m_s,
        grip=value if field == "grip" else 0.8,
        slope_deg=value if field == "slope_deg" else 0.0,
        payload_kg=value if field == "payload_kg" else 0.0,
    )


def _brake_turn_lines(speeds: GridSpeeds) -> list[tuple[Cell, ...]]:
    brake = [
        tuple(
            delayed(
                Cell(
                    test="T2", axis="brake", speed_m_s=speed_m_s, grip=grip, brake_m_s2=brake_m_s2
                ),
                delay_level,
            )
            for brake_m_s2 in (2, 3, 4, 6, 0)
        )
        for speed_m_s, grip, delay_level in product(
            speeds.brake_m_s, (0.1, 0.2, 0.4, 0.8, 1.6), DELAY_LEVELS
        )
    ]
    turn = [
        tuple(
            delayed(
                Cell(test="T3", axis="yaw", speed_m_s=speed_m_s, grip=grip, yaw_rad_s=yaw_rad_s),
                delay_level,
            )
            for yaw_rad_s in (0.25, 0.5, 1.0, 1.5, 2.0)
        )
        for speed_m_s, grip, delay_level in product(
            speeds.shared_m_s, (0.2, 0.4, 0.8), DELAY_LEVELS
        )
    ]
    return brake + turn


def _flagship_lines(speeds: GridSpeeds) -> list[tuple[Cell, ...]]:
    grip_drop = [
        tuple(
            Cell(test="T4", axis="drop", speed_m_s=speed_m_s, grip=grip, grip_drop_fraction=drop)
            for drop in (0.25, 0.5, 0.75, 0.95)
        )
        for speed_m_s, grip in product(speeds.grip_drop_m_s, (0.8, 0.4, 0.2))
    ]
    gains = [
        tuple(
            Cell(
                test="T5",
                axis="delay_gain",
                speed_m_s=speed_m_s,
                leg_delay_ms=delay_ms,
                leg_kp=leg_kp,
            )
            for delay_ms in LEG_DELAYS_MS
        )
        for speed_m_s, leg_kp in product(speeds.delay_gain_m_s, (0.6, 1.0, 1.2))
    ]
    return grip_drop + gains


def _disturbance_lines(speeds: GridSpeeds) -> list[tuple[Cell, ...]]:
    reverse = [
        tuple(
            Cell(test="T8a", axis="reverse", speed_m_s=0, grip=grip, reverse_target_m_s=target)
            for target in (-0.25, -0.5, -1, -1.5, -2)
        )
        for grip in (0.2, 0.5, 0.8)
    ]
    pushes = [
        tuple(
            Cell(
                test="T8b",
                axis="push",
                speed_m_s=speed_m_s,
                push_delta_m_s=delta,
                push_direction=direction,
            )
            for delta in (0.25, 0.5, 0.75, 1, 1.25, 1.5, 2.2)
        )
        for speed_m_s, direction in product((0, *speeds.shared_m_s), ("forward", "sideways"))
    ]
    speed_up = [
        tuple(
            Cell(
                test="T8c",
                axis="acceleration",
                speed_m_s=speed_m_s,
                grip=grip,
                acceleration_m_s2=acceleration,
            )
            for acceleration in (2, 4, 6, 8, 10)
        )
        for speed_m_s, grip in product(speeds.speed_up_start_m_s, (0.3, 0.8))
    ]
    rollover = [
        tuple(
            Cell(
                test="T8d",
                axis="lateral_acceleration",
                speed_m_s=speed_m_s,
                grip=grip,
                yaw_rad_s=acceleration / speed_m_s,
            )
            for acceleration in (2, 4, 6, 8)
        )
        for speed_m_s, grip in product(speeds.rollover_m_s, (0.8, 1.2))
    ]
    return reverse + pushes + speed_up + rollover


def _scenario_lines(speeds: GridSpeeds) -> list[tuple[Cell, ...]]:
    """D109 Q12 organiser scenarios; no lines when ``speeds.scenarios`` is empty."""
    scenarios, lines = speeds.scenarios, []
    if scenarios.standstill_slopes_deg:
        lines.append(
            tuple(
                Cell(test="T1", axis="standstill_slope", speed_m_s=0, slope_deg=slope_deg)
                for slope_deg in scenarios.standstill_slopes_deg
            )
        )
    if scenarios.reverse_slopes_deg:
        lines.append(
            tuple(
                Cell(
                    test="T8a",
                    axis="reverse_slope",
                    speed_m_s=0,
                    slope_deg=slope_deg,
                    reverse_target_m_s=scenarios.reverse_target_m_s,
                )
                for slope_deg in scenarios.reverse_slopes_deg
            )
        )
    if scenarios.payload_speeds_m_s:
        lines.append(
            tuple(
                Cell(
                    test="T1",
                    axis="payload_offset",
                    speed_m_s=speed_m_s,
                    payload_kg=scenarios.payload_kg,
                    payload_offset_m=scenarios.payload_offset_m,
                )
                for speed_m_s in scenarios.payload_speeds_m_s
            )
        )
    lines += [
        tuple(
            Cell(
                test="T8c",
                axis="speed_up_target",
                speed_m_s=start_m_s,
                grip=grip,
                acceleration_m_s2=acceleration,
                speed_up_target_m_s=target_m_s,
            )
            for acceleration in (2, 4, 6, 8, 10)
        )
        for target_m_s, start_m_s, grip in product(
            scenarios.speed_up_targets_m_s, speeds.speed_up_start_m_s, (0.3, 0.8)
        )
    ]
    return lines


def lines_for_policy(
    policy_name: str, speeds: GridSpeeds = DEFAULT_GRID_SPEEDS
) -> list[tuple[Cell, ...]]:
    """Return primary sweep lines, retaining the factorial cell identities."""
    flagship = _flagship_lines(speeds) if policy_name == FLAGSHIP else []
    return (
        _hold_lines(speeds)
        + _brake_turn_lines(speeds)
        + flagship
        + _disturbance_lines(speeds)
        + _scenario_lines(speeds)
    )


def grip_speed_lines(lines: list[tuple[Cell, ...]]) -> list[tuple[Cell, ...]]:
    """Transpose T1 grip lines to also find speed edges at fixed grip."""
    groups: dict[tuple[str, float], set[Cell]] = {}
    for line in lines:
        for cell in line:
            if cell.test == "T1" and cell.axis == "grip":
                groups.setdefault((cell.delay_level, cell.grip), set()).add(cell)
    return [tuple(sorted(group, key=lambda cell: cell.speed_m_s)) for group in groups.values()]
