"""Define Stage 2 targets in the column order written by collect."""

from dataclasses import dataclass
from typing import Literal

HeadKind = Literal["gauss", "bern", "aux"]


@dataclass(frozen=True)
class Head:
    """Describe a named target, its output distribution, and its reader stages.

    Gaussian heads predict a mean and spread. Bernoulli heads predict a
    probability. Auxiliary columns supply labels, slices, or checks.
    """

    name: str
    kind: HeadKind
    read_by: tuple[str, ...]


# Keep this order aligned with the truth row written by collect.
RECORDED_HEADS = (
    Head("vx", "gauss", ("S3", "S4")),
    Head("vy", "gauss", ("S3", "S4")),
    Head("vz", "gauss", ("S4",)),
    Head("height", "gauss", ("S3", "S4")),
    Head("vx_com", "gauss", ("S3", "S4")),
    Head("vy_com", "gauss", ("S3", "S4")),
    Head("contact_FL", "bern", ("S4",)),
    Head("contact_FR", "bern", ("S4",)),
    Head("contact_RL", "bern", ("S4",)),
    Head("contact_RR", "bern", ("S4",)),
    Head("slip_FL", "gauss", ("S3",)),
    Head("slip_FR", "gauss", ("S3",)),
    Head("slip_RL", "gauss", ("S3",)),
    Head("slip_RR", "gauss", ("S3",)),
    Head("slip_flag_FL", "bern", ("S3",)),
    Head("slip_flag_FR", "bern", ("S3",)),
    Head("slip_flag_RL", "bern", ("S3",)),
    Head("slip_flag_RR", "bern", ("S3",)),
    Head("grip", "gauss", ("S3",)),
    Head("payload", "gauss", ("S3", "S4")),
    Head("payload_z", "gauss", ("S4",)),
    Head("slope", "gauss", ("S3", "S4")),
    Head("side_slope", "gauss", ("S3", "S4")),
    Head("motor", "gauss", ("S3",)),
    Head("rolling", "gauss", ("S3",)),
    Head("sinkage", "gauss", ("S3", "S4")),
    Head("stickiness", "gauss", ("S4",)),
    Head("air_drag", "gauss", ("S3",)),
    Head("resistance", "gauss", ("S3",)),
    Head("cmd_delay_ms", "gauss", ("S3", "S4")),  # G1 (D54)
    Head("obs_delay_ms", "gauss", ("S3", "S4")),  # G1 (D54)
    Head("tick_s", "gauss", ("S4",)),
    Head("bus_sag", "gauss", ("S3",)),
    Head("battery_r", "gauss", ("S3",)),
    Head("push_recent", "bern", ("S4", "S5")),
    Head("drop_recent", "bern", ("S4", "S5")),
    Head("saturated", "bern", ("S3", "S5")),
    Head("use_FL_hip", "gauss", ("S3", "S5")),
    Head("use_FL_thigh", "gauss", ("S3", "S5")),
    Head("use_FL_calf", "gauss", ("S3", "S5")),
    Head("use_FL_wheel", "gauss", ("S3", "S5")),
    Head("use_FR_hip", "gauss", ("S3", "S5")),
    Head("use_FR_thigh", "gauss", ("S3", "S5")),
    Head("use_FR_calf", "gauss", ("S3", "S5")),
    Head("use_FR_wheel", "gauss", ("S3", "S5")),
    Head("use_RL_hip", "gauss", ("S3", "S5")),
    Head("use_RL_thigh", "gauss", ("S3", "S5")),
    Head("use_RL_calf", "gauss", ("S3", "S5")),
    Head("use_RL_wheel", "gauss", ("S3", "S5")),
    Head("use_RR_hip", "gauss", ("S3", "S5")),
    Head("use_RR_thigh", "gauss", ("S3", "S5")),
    Head("use_RR_calf", "gauss", ("S3", "S5")),
    Head("use_RR_wheel", "gauss", ("S3", "S5")),
    Head("mu_used_FL", "aux", ()),
    Head("mu_used_FR", "aux", ()),
    Head("mu_used_RL", "aux", ()),
    Head("mu_used_RR", "aux", ()),
    Head("grip_bound", "aux", ()),
    Head("motor_bound", "aux", ()),
    Head("grip_margin", "gauss", ("S3",)),  # G4 (D54)
    Head("torque_headroom", "gauss", ("S3",)),  # G4 (D54)
    Head("fall", "aux", ()),
    Head("leg_hit", "aux", ()),
    Head("probe_active", "aux", ()),
    Head("event_slip", "aux", ()),
    Head("event_saturation", "aux", ()),
    Head("event_action_step", "aux", ()),
)

# Dataset labels derive these from the episode clock. An unfinished
# horizon or a blow-up leaves the label missing.
DERIVED_HEADS = (
    Head("fall_h05", "bern", ("S3", "S5")),
    Head("fall_h10", "bern", ("S3", "S5")),
)

DROP_HEADS = (
    Head("drop_recent_v3", "aux", ()),
    Head("drop_height_log", "gauss", ("S4", "S5")),
)
PUSH_HEADS = (Head("push_impulse_log", "gauss", ("S4", "S5")),)
PUSH_OVERRIDE_HEADS = (Head("push_recent_configured", "aux", ()),)
GRIP_CHANGE_HEADS = (
    Head("grip_changed_recent", "bern", ("S3",)),
    Head("grip_ratio_log", "gauss", ("S3",)),
    Head("time_since_grip_change_s", "gauss", ("S3",)),
    Head("grip_lower_bound", "gauss", ("S3",)),
)
# Q10 / D109 [WA]: self contact fails a run like a fall; a 1 s "recent" label and the minimum
# self clearance (m, capped at the probe's search range). Appended last so older columns keep
# their positions.
SELF_CONTACT_HEADS = (
    Head("self_contact_recent", "bern", ("S3", "S5")),
    Head("min_self_clearance_m", "gauss", ("S3", "S5")),
)
OPTIONAL_HEADS = (
    DROP_HEADS + PUSH_HEADS + GRIP_CHANGE_HEADS + PUSH_OVERRIDE_HEADS + SELF_CONTACT_HEADS
)

RECORDED_HEAD_NAMES = [head.name for head in RECORDED_HEADS]
EXTENDED_HEAD_NAMES = [*RECORDED_HEAD_NAMES, *(head.name for head in OPTIONAL_HEADS)]
RECORDED_COLUMN_BY_NAME = {name: index for index, name in enumerate(EXTENDED_HEAD_NAMES)}
HEAD_BY_NAME = {head.name: head for head in (*RECORDED_HEADS, *DERIVED_HEADS)}
HEAD_BY_NAME_WITH_OPTIONAL = HEAD_BY_NAME | {head.name: head for head in OPTIONAL_HEADS}


def canonical_truth_names(names: list[str]) -> list[str]:
    """Use legacy width unless the input declares an optional target."""
    if any(name in names for name in EXTENDED_HEAD_NAMES[len(RECORDED_HEAD_NAMES) :]):
        return EXTENDED_HEAD_NAMES
    return RECORDED_HEAD_NAMES


FALL_HEAD_NAMES = [head.name for head in DERIVED_HEADS]
