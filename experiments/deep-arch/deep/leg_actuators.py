"""Leg actuator choices and nominal evaluator DC motor parameters."""

from typing import Literal

LegActuatorLaw = Literal["dyno_p50", "evaluator_dc"]
DEFAULT_LEG_ACTUATOR_LAW = "dyno_p50"
EVALUATOR_HIP_THIGH_DC = (40.0, 19.0315)
EVALUATOR_KNEE_DC = (80.0, 9.51575)


def check_leg_actuator_law(law: str) -> None:
    """Reject unknown configuration values."""
    if law not in ("dyno_p50", "evaluator_dc"):
        raise ValueError(f"unknown leg_actuator_law {law!r}")


def require_matching_leg_actuator_law(actual: str, expected: str, source: str) -> None:
    """Reject an artifact built for a different leg torque law."""
    if actual != expected:
        raise ValueError(f"{source}: leg_actuator_law is {actual!r}, expected {expected!r}")
