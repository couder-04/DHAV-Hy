"""Flatten one S3 episode JSON into one episodes.csv row."""

from collections import Counter

from deep.s3.harness.timeline import Phase
from deep.s3.metrics.smoothness import SMOOTHNESS_KEYS

PHASE_NAMES = tuple(phase.name.lower() for phase in Phase)
EVENT_KINDS = ("fall", "leg_hit", "off_terrain")
PHASE_GROUPS = ("effort", "tracking", "gate", "torque_margin")
LEAD_COLUMNS = (
    "policy",
    "test",
    "cell_id",
    "seed_index",
    "seed",
    "priority",
    "outcome",
    "fall",
    "leg_hit",
    "off_terrain",
    "stop_timeout",
    "early_stopped",
    "sensor_noise",
    "patch_timeout",
    "t_tilt_s",
    "t_low_clearance_s",
    "first_event_kind",
    "first_event_phase",
    "first_event_time_s",
    "first_leg_hit_pairs",
    *(f"events_{kind}" for kind in EVENT_KINDS),
    "smoothness_source",
)


def _scalar_items(prefix: str, values: dict) -> dict:
    """Flatten nested numbers and booleans; lists and strings are skipped."""
    items = {}
    for key, value in values.items():
        name = f"{prefix}.{key}"
        if isinstance(value, dict):
            items |= _scalar_items(name, value)
        elif value is None or isinstance(value, bool | int | float):
            items[name] = value
    return items


def _first_cause_time(events: list[dict], cause: str) -> float | None:
    return next((event["time_s"] for event in events if cause in event.get("causes", [])), None)


def _event_columns(events: list[dict]) -> dict:
    first = events[0] if events else {}
    first_leg_hit = next((event for event in events if event["kind"] == "leg_hit"), {})
    counts = Counter(event["kind"] for event in events)
    return {
        "t_tilt_s": _first_cause_time(events, "fall_tilt"),
        "t_low_clearance_s": _first_cause_time(events, "fall_low_height"),
        "first_event_kind": first.get("kind"),
        "first_event_phase": first.get("phase"),
        "first_event_time_s": first.get("time_s"),
        # Pairs are "<robot geom>:<terrain geom>" names, as the harness records them.
        "first_leg_hit_pairs": ";".join(first_leg_hit.get("pairs", [])),
        **{f"events_{kind}": counts.get(kind, 0) for kind in EVENT_KINDS},
    }


def _phase_columns(phases: dict) -> tuple[dict, str]:
    columns: dict = {}
    has_smoothness = False
    for phase_name in PHASE_NAMES:
        phase = phases.get(phase_name, {})
        for group in PHASE_GROUPS:
            columns |= _scalar_items(f"{phase_name}.{group}", phase.get(group, {}))
        smoothness = phase.get("smoothness") or {}
        has_smoothness |= bool(smoothness)
        # Fixed columns so a JSON without smoothness leaves them empty.
        columns |= {
            f"{phase_name}.smoothness.{key}": smoothness.get(key) for key in SMOOTHNESS_KEYS
        }
    return columns, "episode_json" if has_smoothness else "missing"


def _self_contact_columns(row: dict) -> dict:
    metrics = row.get("self_contact_metrics")
    if metrics is None:
        return {}
    return {
        "self_contact": row["self_contact"],
        "self_contact_ticks": metrics["self_contact_ticks"],
        "test_self_contact_ticks": metrics["test_self_contact_ticks"],
        "self_contact_max_normal_force_n": metrics["max_normal_force_n"],
        "self_contact_pairs": ";".join(metrics["pair_ticks"]),
        "min_self_clearance_m": metrics["min_clearance_m"],
        "min_self_clearance_pair": metrics["min_clearance_pair"],
    }


def episode_row(row: dict, priority: int | None) -> dict:
    """Return the flat episodes.csv row of one episode JSON.

    ``priority`` is the lowest priority of a line holding the cell (None
    when no line file lists it).
    """
    phase_columns, smoothness_source = _phase_columns(row.get("phases", {}))
    return {
        **{key: row.get(key) for key in LEAD_COLUMNS[:14]},
        "priority": priority,
        **_event_columns(row.get("events", [])),
        "smoothness_source": smoothness_source,
        **{f"settings.{key}": value for key, value in row.get("settings", {}).items()},
        **_self_contact_columns(row),
        **phase_columns,
    }
