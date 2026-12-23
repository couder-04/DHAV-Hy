"""Part B physical-factor registry (ranges, product floor, wheel coupling).

Frozen numbers match ops_kit/hil/docs/PART_B_PHYSICAL_FACTOR_SETS.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

PRODUCT_FLOOR = 0.72
DEFAULT_MOTOR = 1.0
DEFAULT_VOLTAGE = 1.0

# Catalogs whose case specs own payload / push / ramp / joint friction.
CASE_OWNED_PHYSICS_CATALOGS = frozenset({"rob", "om", "ob", "official"})
CASE_OWNED_KEYS = frozenset({"payload", "push", "ramp_deg", "joint_friction"})

# Allowed overlays onto case-owned catalogs (Part B filtered bundle).
ALLOWED_OVERLAY_KEYS = frozenset(
    {
        "motor_strength_global",
        "supply_voltage",
        "kp_scale",
        "kd_scale",
        "act_lag_ms",
        "act_jitter_ms",
        "obs_delay_ms",
        "can_write_ms",
        "gyro_noise",
        "gyro_bias",
        "encoder_offset",
        "frame_drop",
        "action_filter",
        "wheel_max_speed",
        "wheel_speed_mode",
        "backlash",
        "joint_compliance",
        "air_drag",
        "cable_drag",
        "cable_tug",
        "load_sim",
        "rc_link",
    }
)

WHEEL_GROUP = frozenset({"wheel_max_speed", "wheel_speed_mode"})
WHEEL_MODES = frozenset({"damp", "v_nl"})
HALTON_CONVENTION = "1-based"
DIM_WHEEL_W = "dim_wheel_w"
DIM_WHEEL_MODE = "dim_wheel_mode"


@dataclass(frozen=True)
class FactorRow:
    name: str
    add: Any = None
    remove: Any = None
    rand: tuple[float, float] | None = None
    unit: str = ""
    choices: tuple[str, ...] | None = None
    coupled: tuple[str, ...] = ()


# Physical rows that Part B corrects / introduces (plus common timing used by named sets).
REGISTRY: dict[str, FactorRow] = {
    "motor_strength_global": FactorRow("motor_strength_global", add=0.85, remove=1.0, rand=(0.80, 1.0), unit="x nominal"),
    "kp_scale": FactorRow("kp_scale", rand=(0.80, 1.15), unit="x nominal"),
    "supply_voltage": FactorRow("supply_voltage", rand=(0.85, 1.0), unit="x nominal"),
    "joint_friction": FactorRow("joint_friction", rand=(0.0, 0.45), unit="N.m"),
    "wheel_friction": FactorRow("wheel_friction", rand=(0.0, 0.12), unit="N.m"),
    "backlash": FactorRow("backlash", add=0.005, remove=0.0, rand=(0.0, 0.01), unit="rad"),
    "joint_compliance": FactorRow("joint_compliance", add=0.0005, remove=0.0, rand=(0.0, 0.001), unit="rad/N.m"),
    "payload": FactorRow("payload", add=(10.0, 0.0, 0.0, 14.0), remove=None, unit="kg/cm"),
    "push": FactorRow("push", add=(250.0, 0.1), remove=None, unit="N/s"),
    "air_drag": FactorRow("air_drag", add=0.5, remove=0.0, rand=(0.0, 1.0)),
    "cable_drag": FactorRow("cable_drag", add=3.0, remove=0.0, rand=(0.0, 6.0), unit="N"),
    "cable_tug": FactorRow("cable_tug", add=2.0, remove=0.0, rand=(0.0, 4.0), unit="N"),
    "ramp_deg": FactorRow("ramp_deg", add=10.0, remove=0.0, unit="deg"),
    "gyro_noise": FactorRow("gyro_noise", rand=(0.0, 0.1), unit="rad/s"),
    "gyro_bias": FactorRow("gyro_bias", rand=(0.0, 0.02), unit="rad/s"),
    "encoder_offset": FactorRow("encoder_offset", rand=(0.0, 0.02), unit="rad"),
    "frame_drop": FactorRow("frame_drop", rand=(0.0, 0.06), unit="prob"),
    "action_filter": FactorRow("action_filter", add=0.2, remove=0.0, rand=(0.0, 0.4)),
    "can_write_ms": FactorRow("can_write_ms", add=2.0, remove=0.0, rand=(1.0, 4.0), unit="ms"),
    "act_lag_ms": FactorRow("act_lag_ms", rand=(0.0, 20.0), unit="ms"),
    "act_jitter_ms": FactorRow("act_jitter_ms", rand=(0.0, 4.0), unit="ms"),
    "obs_delay_ms": FactorRow("obs_delay_ms", add=4.0, remove=0.0, rand=(0.0, 8.0), unit="ms"),
    "load_sim": FactorRow("load_sim", add="hw", remove="off", choices=("auto", "hw", "off")),
    "rc_link": FactorRow("rc_link", add=True, remove=False),
    "wheel_max_speed": FactorRow(
        "wheel_max_speed",
        add=34.0,
        rand=(33.0, 35.0),
        unit="rad/s",
        coupled=("wheel_speed_mode",),
    ),
    "wheel_speed_mode": FactorRow(
        "wheel_speed_mode",
        add="damp",
        choices=("damp", "v_nl"),
        coupled=("wheel_max_speed",),
    ),
}


def batch_wheel_pin(set_num: int) -> tuple[float, str] | None:
    """Batch 3–5 wheel pins. Sets 1–20 → None (leave model untouched)."""
    if set_num < 21:
        return None
    if set_num in (41, 42, 50):
        w = 33.0
    elif set_num in (21, 30):
        w = 35.0
    else:
        w = 34.0
    mode = "damp" if set_num % 2 == 1 else "v_nl"
    return w, mode
