"""Scenario expansion for the 33-35 rad/s wheel speed cap battery set (design section 1.2)."""

from deep.s4.battery.config import (
    LONG_RUN_DURATION_S,
    WHEEL_CAP_SET,
    BatteryConfig,
    CommandSegment,
    WheelCapScenarios,
)
from deep.s4.battery.scenarios import (
    ORGANISER_PAYLOAD_KG,
    ORGANISER_PAYLOAD_OFFSET_M,
    ORGANISER_PUSH_SPEED_M_S,
    ORGANISER_RAMP_SLOPES_DEG,
    Scenario,
    both_pushes_specs,
    repeated_segments,
)

LAUNCH_BRAKE_SEGMENTS = (
    CommandSegment(duration_s=4.0, vx_m_s=8.0),
    CommandSegment(duration_s=2.0, vx_m_s=0.0),
    CommandSegment(duration_s=4.0, vx_m_s=11.0),
    CommandSegment(duration_s=2.5, vx_m_s=0.0),
)
UPHILL_COMMANDS_M_S = (0.0, 6.0, 11.0)
DOWNHILL_FORWARD_COMMANDS_M_S = (3.0, 6.0)
DOWNHILL_REVERSE_FALLBACK_COMMANDS_M_S = (-1.0, -3.0, -6.0)
PAYLOAD_COMMANDS_M_S = (3.0, 6.0, 11.0)
TURN_COMMANDS = ((4.0, 1.0), (6.0, -0.8))  # (vx_m_s, yaw_rad_s)
LATERAL_COMMANDS = ((0.0, 1.5), (3.0, 1.0))  # (vx_m_s, vy_m_s)


def _cap_tag(cap_rad_s: float) -> str:
    return f"cap{cap_rad_s:g}"


def _make_scenario(
    spec: WheelCapScenarios,
    cap_rad_s: float,
    suffix: str,
    kind: str,
    segments: tuple[CommandSegment, ...],
    **extra: object,
) -> Scenario:
    return Scenario(
        name=f"{WHEEL_CAP_SET}/{_cap_tag(cap_rad_s)}_{suffix}",
        scenario_set=WHEEL_CAP_SET,
        kind=kind,
        segments=segments,
        wheel_speed_cap_rad_s=cap_rad_s,
        wheel_cap_model=spec.wheel_cap_model,
        **extra,
    )


def _speed_and_launch_scenarios(spec: WheelCapScenarios) -> list[Scenario]:
    bands = [
        _make_scenario(
            spec,
            cap_rad_s,
            f"band_vx_{vx_m_s:+g}",
            "cap_band",
            (CommandSegment(duration_s=spec.command_duration_s, vx_m_s=vx_m_s),),
        )
        for cap_rad_s in spec.caps_rad_s
        for vx_m_s in spec.band_commands_m_s
    ]
    dashes = [
        _make_scenario(
            spec,
            cap_rad_s,
            f"dash_vx_{spec.dash_command_m_s:+g}",
            "cap_dash",
            (CommandSegment(duration_s=spec.dash_duration_s, vx_m_s=spec.dash_command_m_s),),
        )
        for cap_rad_s in spec.caps_rad_s
    ]
    launches = [
        _make_scenario(spec, cap_rad_s, "launch_brake", "cap_launch_brake", LAUNCH_BRAKE_SEGMENTS)
        for cap_rad_s in spec.caps_rad_s
    ]
    return bands + dashes + launches


def _slope_scenarios(spec: WheelCapScenarios) -> list[Scenario]:
    stress = spec.stress_cap_rad_s
    ref = spec.reference_cap_rad_s
    duration_s = spec.command_duration_s
    uphill_pairs = [
        (stress, slope_deg, vx_m_s)
        for slope_deg in ORGANISER_RAMP_SLOPES_DEG
        for vx_m_s in UPHILL_COMMANDS_M_S
    ] + [(ref, 25.0, 11.0)]
    if spec.include_downhill_forward:
        downhill_pairs = (
            [
                (stress, -slope_deg, vx_m_s)
                for slope_deg in ORGANISER_RAMP_SLOPES_DEG
                for vx_m_s in DOWNHILL_FORWARD_COMMANDS_M_S
            ]
            + [(ref, -25.0, 6.0)]
            + [(stress, slope_deg, -1.0) for slope_deg in ORGANISER_RAMP_SLOPES_DEG]
        )
    else:
        # Fallback when S3 terrain only supports positive slope_deg: reverse downhill.
        downhill_pairs = [
            (stress, slope_deg, vx_m_s)
            for slope_deg in ORGANISER_RAMP_SLOPES_DEG
            for vx_m_s in DOWNHILL_REVERSE_FALLBACK_COMMANDS_M_S
        ] + [(ref, 25.0, -6.0)]
    return [
        _make_scenario(
            spec,
            cap_rad_s,
            f"slope_{slope_deg:+g}deg_vx_{vx_m_s:+g}",
            "cap_slope",
            (CommandSegment(duration_s=duration_s, vx_m_s=vx_m_s),),
            slope_deg=slope_deg,
        )
        for cap_rad_s, slope_deg, vx_m_s in uphill_pairs + downhill_pairs
    ]


def _stress_and_manoeuvre_scenarios(
    config: BatteryConfig, spec: WheelCapScenarios
) -> list[Scenario]:
    stress = spec.stress_cap_rad_s
    ref = spec.reference_cap_rad_s
    duration_s = spec.command_duration_s
    payload_pairs = [(stress, vx) for vx in PAYLOAD_COMMANDS_M_S] + [(ref, 11.0)]
    payloads = [
        _make_scenario(
            spec,
            cap_rad_s,
            f"payload_{ORGANISER_PAYLOAD_KG:g}kg_vx_{vx_m_s:+g}",
            "cap_payload",
            (CommandSegment(duration_s=duration_s, vx_m_s=vx_m_s),),
            payload_kg=ORGANISER_PAYLOAD_KG,
            payload_offset_m=ORGANISER_PAYLOAD_OFFSET_M,
        )
        for cap_rad_s, vx_m_s in payload_pairs
    ]
    turn_pairs = [(stress, vx, yaw) for vx, yaw in TURN_COMMANDS] + [(ref, 6.0, -0.8)]
    turns = [
        _make_scenario(
            spec,
            cap_rad_s,
            f"turn_vx_{vx_m_s:+g}_yaw_{yaw_rad_s:+g}",
            "cap_turn",
            (CommandSegment(duration_s=duration_s, vx_m_s=vx_m_s, yaw_rad_s=yaw_rad_s),),
        )
        for cap_rad_s, vx_m_s, yaw_rad_s in turn_pairs
    ]
    laterals = [
        _make_scenario(
            spec,
            stress,
            f"lateral_vx_{vx_m_s:+g}_vy_{vy_m_s:+g}",
            "cap_lateral",
            (CommandSegment(duration_s=duration_s, vx_m_s=vx_m_s, vy_m_s=vy_m_s),),
        )
        for vx_m_s, vy_m_s in LATERAL_COMMANDS
    ]
    push_segment = (CommandSegment(duration_s=duration_s, vx_m_s=ORGANISER_PUSH_SPEED_M_S),)
    pushes = [
        _make_scenario(
            spec,
            stress,
            f"push_{index}_{push.force_n:g}N_{push.direction}",
            "cap_push",
            push_segment,
            push=push,
        )
        for index, push in enumerate(config.organiser.pushes)
    ]
    if len(config.organiser.pushes) > 1:
        gap_s = config.organiser.both_pushes_gap_s
        first, later = both_pushes_specs(config.organiser.pushes, gap_s, duration_s)
        pushes.append(
            _make_scenario(
                spec,
                stress,
                f"push_both_{gap_s:g}s_apart",
                "cap_push",
                push_segment,
                push=first,
                later_pushes=later,
            )
        )
    return payloads + turns + laterals + pushes


def wheel_cap_scenarios(config: BatteryConfig) -> list[Scenario]:
    """Build all scenarios of the ``wheel_cap`` battery set (62 short + optional long run)."""
    spec = config.wheel_cap or WheelCapScenarios()
    scenarios = (
        _speed_and_launch_scenarios(spec)
        + _slope_scenarios(spec)
        + _stress_and_manoeuvre_scenarios(config, spec)
    )
    if spec.include_long_run:
        scenarios.append(
            _make_scenario(
                spec,
                spec.stress_cap_rad_s,
                "long_run_5_minutes",
                "cap_long_run",
                repeated_segments(config.d77.long_run_pattern, LONG_RUN_DURATION_S),
            )
        )
    return scenarios
