"""Read a battery config from JSON; every required field must be present."""

import json
from pathlib import Path

from deep.s4.battery.config import (
    BatteryConfig,
    CommandSegment,
    CompareRules,
    D77Scenarios,
    OrganiserScenarios,
    PushSpec,
    RunTiming,
    ScoreRules,
    WorldSettings,
)


def battery_config_from_dict(values: dict) -> BatteryConfig:
    """Build a ``BatteryConfig`` from nested plain values (lists become tuples)."""
    d77 = dict(values["d77"])
    d77["band_commands_m_s"] = tuple(d77["band_commands_m_s"])
    d77["long_run_pattern"] = tuple(
        CommandSegment(**segment) for segment in d77["long_run_pattern"]
    )
    organiser = dict(values["organiser"])
    organiser["pushes"] = tuple(PushSpec(**push) for push in organiser["pushes"])
    top_level = {
        key: values[key]
        for key in ("episode_seed_count", "line_seed_count", "base_seed")
        if key in values
    }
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
