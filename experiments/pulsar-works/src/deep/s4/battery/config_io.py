"""Read a battery config from JSON; every required field must be present."""

import json
from pathlib import Path

from deep.s4.battery.config import (
    BatteryConfig,
    CommandSegment,
    CompareRules,
    D77Scenarios,
    OrganiserFallRule,
    OrganiserScenarios,
    PushSpec,
    RunTiming,
    ScoreRules,
    WheelCapScenarios,
    WorldSettings,
)


def _wheel_cap_from_dict(values: dict | None) -> WheelCapScenarios | None:
    if values is None:
        return None
    parsed = dict(values)
    for key in ("caps_rad_s", "band_commands_m_s"):
        if key in parsed:
            parsed[key] = tuple(parsed[key])
    return WheelCapScenarios(**parsed)


def battery_config_from_dict(values: dict) -> BatteryConfig:
    """Build a ``BatteryConfig`` from nested plain values (lists become tuples)."""
    d77 = dict(values["d77"])
    d77["band_commands_m_s"] = tuple(d77["band_commands_m_s"])
    d77["long_run_pattern"] = tuple(
        CommandSegment(**segment) for segment in d77["long_run_pattern"]
    )
    organiser = dict(values["organiser"])
    organiser["pushes"] = tuple(PushSpec(**push) for push in organiser["pushes"])
    if isinstance(organiser.get("fall_rule"), dict):
        organiser["fall_rule"] = OrganiserFallRule(**organiser["fall_rule"])
    top_level = {
        key: values[key]
        for key in ("episode_seed_count", "line_seed_count", "base_seed", "wheel_target_clip_rad_s")
        if key in values
    }
    if "wheel_cap" in values:
        top_level["wheel_cap"] = _wheel_cap_from_dict(values["wheel_cap"])
    if "save_trace_kinds" in values:
        top_level["save_trace_kinds"] = tuple(values["save_trace_kinds"])
    return BatteryConfig(
        timing=RunTiming(**values["timing"]),
        world=WorldSettings(**values["world"]),
        d77=D77Scenarios(**d77),
        organiser=OrganiserScenarios(**organiser),
        score=ScoreRules(**values["score"]),
        compare=CompareRules(**values["compare"]),
        scenario_sets=tuple(values["scenario_sets"]),
        **top_level,
    )


def load_battery_config(path: Path) -> BatteryConfig:
    """Read a battery config JSON file."""
    with path.open(encoding="utf-8") as stream:
        return battery_config_from_dict(json.load(stream))
