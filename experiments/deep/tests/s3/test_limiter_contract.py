"""Freeze the S3 output contract (D42): order, sizes, units, mirror behaviour."""

import math
from pathlib import Path

from deep.s3.limiter.contract import (
    S3_OUTPUT_FIELDS,
    S3_OUTPUT_SIZE,
    S3_OUTPUT_SLICES,
    mirror_signs,
)
from tests.s3 import run_checks

EXPECTED_FIELDS = [
    ("command_u", 3, "m/s, m/s, rad/s", ("even", "odd", "odd")),
    ("vx_max", 1, "m/s", ("even",)),
    ("vx_min", 1, "m/s", ("even",)),
    ("vy_max", 1, "m/s", ("even",)),
    ("wz_max", 1, "rad/s", ("even",)),
    ("a_brake_max", 1, "m/s2", ("even",)),
    ("a_accel_max", 1, "m/s2", ("even",)),
    ("vw_max", 1, "m/s2", ("even",)),
    ("torque_available_lb", 4, "N m", ("even",) * 4),
    ("caps_h05", 6, "m/s x4, m/s2 x2", ("even",) * 6),
    ("caps_h10", 6, "m/s x4, m/s2 x2", ("even",) * 6),
    ("p_fall", 1, "1", ("even",)),
    ("p_fall_spread", 1, "1", ("even",)),
    ("command_gap", 3, "m/s, m/s, rad/s", ("even", "odd", "odd")),
    ("stand_flag", 1, "1", ("even",)),
    ("push_hold_flag", 1, "1", ("even",)),
    ("mode_scores", 3, "1", ("even",) * 3),
    ("safe_mode_flag", 1, "1", ("even",)),
]


def test_fields_frozen(_output: Path) -> None:
    actual = [(field.name, field.size, field.unit, field.mirror) for field in S3_OUTPUT_FIELDS]
    assert actual == EXPECTED_FIELDS
    assert S3_OUTPUT_SIZE == 37


def test_slices_and_mirror(_output: Path) -> None:
    assert S3_OUTPUT_SLICES["command_u"] == (0, 3)
    assert S3_OUTPUT_SLICES["torque_available_lb"] == (10, 14)
    assert S3_OUTPUT_SLICES["safe_mode_flag"] == (36, 37)
    signs = mirror_signs()
    assert len(signs) == 37 and not any(math.isnan(sign) for sign in signs)
    assert signs[:3] == [1.0, -1.0, -1.0] and signs[28:31] == [1.0, -1.0, -1.0]


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run contract checks."""
    return run_checks(output_dir, globals())
