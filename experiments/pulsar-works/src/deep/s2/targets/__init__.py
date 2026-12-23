"""Describe recorded truth columns and derived labels for Stage 2.

Look up a saved column or label by name to get its Head record with
kind and reader stages. Recorded names follow the collection layout.

>>> from deep.s2.targets import HEAD_BY_NAME, RECORDED_HEAD_NAMES
>>> first_head = HEAD_BY_NAME[RECORDED_HEAD_NAMES[0]]
>>> first_head.read_by
('S3', 'S4')
"""

from deep.s2.targets.groups import (
    DEFAULT_GUESSES,
    E13_GUESSES,
    FALL_HORIZON_S,
    JOINT_NAMES,
    LABEL_MODES,
    NEW_CANDIDATES,
    SIGMA_FLOOR,
    WHEEL_NAMES,
)
from deep.s2.targets.heads import (
    DERIVED_HEADS,
    FALL_HEAD_NAMES,
    HEAD_BY_NAME,
    HEAD_BY_NAME_WITH_OPTIONAL,
    RECORDED_COLUMN_BY_NAME,
    RECORDED_HEAD_NAMES,
    RECORDED_HEADS,
    Head,
    HeadKind,
)

__all__ = [
    "DEFAULT_GUESSES",
    "DERIVED_HEADS",
    "E13_GUESSES",
    "FALL_HEAD_NAMES",
    "FALL_HORIZON_S",
    "HEAD_BY_NAME",
    "HEAD_BY_NAME_WITH_OPTIONAL",
    "JOINT_NAMES",
    "LABEL_MODES",
    "NEW_CANDIDATES",
    "RECORDED_COLUMN_BY_NAME",
    "RECORDED_HEAD_NAMES",
    "RECORDED_HEADS",
    "SIGMA_FLOOR",
    "WHEEL_NAMES",
    "Head",
    "HeadKind",
]
