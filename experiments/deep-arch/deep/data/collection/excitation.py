"""Schedule and apply round 3 command and action excitation."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy.typing import NDArray

from deep.s0.commands import UNIFORM_HOLD_RANGE_S
from deep.s1.frame_layout import WHEEL_JOINTS

WHEEL_INDICES = list(WHEEL_JOINTS)
FRONT_LEFT_KNEE_INDEX = 2


class ExcitingSegment(IntEnum):
    """Identify the active excitation in the recorded per-tick stream."""

    NONE = 0
    HARD_BRAKE = 1
    WHEEL_SPIN = 2
    ACTION_STEP = 3
    STANDSTILL = 4


@dataclass(frozen=True, kw_only=True)
class ExcitingSegmentOptions:
    """Set provisional spacing and magnitudes using the existing probe scales."""

    placeholder_interval_s: float = UNIFORM_HOLD_RANGE_S[0]
    placeholder_brake_duration_s: float = 0.2
    placeholder_wheel_spin_duration_s: float = 1.5
    placeholder_wheel_spin_action: float = 6.0
    placeholder_action_step_duration_s: float = 0.2
    placeholder_action_step: float = 0.3
    standstill_duration_s: float = 1.5

    def __post_init__(self) -> None:
        """Require positive durations that fit in one interval."""
        durations_s = tuple(self.durations_s().values())
        if not all(0 < duration_s <= self.placeholder_interval_s for duration_s in durations_s):
            raise ValueError("exciting segment durations must be positive and fit the interval")

    def durations_s(self) -> dict[ExcitingSegment, float]:
        """Return the segment order and its hold durations in seconds."""
        return {
            ExcitingSegment.HARD_BRAKE: self.placeholder_brake_duration_s,
            ExcitingSegment.WHEEL_SPIN: self.placeholder_wheel_spin_duration_s,
            ExcitingSegment.ACTION_STEP: self.placeholder_action_step_duration_s,
            ExcitingSegment.STANDSTILL: self.standstill_duration_s,
        }


class ExcitingSegments:
    """Overlay short excitation segments on the regular command schedule."""

    def __init__(self, options: ExcitingSegmentOptions, duration_s: float) -> None:
        self.options = options
        self.duration_s = duration_s
        self._durations_s = options.durations_s()
        self._segment_order = tuple(self._durations_s)

    def active(self, elapsed_s: float) -> ExcitingSegment:
        """Return the segment that fits before episode end, or NONE."""
        interval_s = self.options.placeholder_interval_s
        slot_index = int(elapsed_s // interval_s)
        if slot_index == 0:
            return ExcitingSegment.NONE
        segment = self._segment_order[(slot_index - 1) % len(self._segment_order)]
        end_s = slot_index * interval_s + self._durations_s[segment]
        if elapsed_s < end_s <= self.duration_s:
            return segment
        return ExcitingSegment.NONE

    def apply_action(self, segment: ExcitingSegment, action: NDArray[np.float32]) -> None:
        """Modify the normalized float32 action vector (16,) in place."""
        if segment == ExcitingSegment.HARD_BRAKE:
            action[WHEEL_INDICES] = 0.0
        elif segment == ExcitingSegment.WHEEL_SPIN:
            spin_action = self.options.placeholder_wheel_spin_action
            # Opposing front and rear wheel targets limit bulk translation.
            action[WHEEL_INDICES] = (spin_action, spin_action, -spin_action, -spin_action)
        elif segment == ExcitingSegment.ACTION_STEP:
            action[FRONT_LEFT_KNEE_INDEX] += self.options.placeholder_action_step
