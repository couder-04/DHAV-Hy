"""Track falls, terrain exits and segment exposure on the recorded policy clock."""

from collections import Counter

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.episode_parts import EpisodeMetadata, RecordedTick
from deep.data.collection.excitation import ExcitingSegment
from deep.data.collection.terrain import FIELD_X_RANGE_M, FIELD_Y_RANGE_M
from deep.s2.targets import RECORDED_COLUMN_BY_NAME


def _is_off_terrain(position_terrain_m: NDArray[np.floating], plane_half_size_m: float) -> bool:
    position_x_m, position_y_m = position_terrain_m[:2]
    return bool(
        position_x_m < FIELD_X_RANGE_M[0]
        or position_x_m > FIELD_X_RANGE_M[1]
        or position_y_m < FIELD_Y_RANGE_M[0]
        or position_y_m > FIELD_Y_RANGE_M[1]
        or (plane_half_size_m > 0 and abs(position_x_m) > plane_half_size_m)
        or (plane_half_size_m > 0 and abs(position_y_m) > plane_half_size_m)
    )


class FallContext:
    """Accumulate first events and one policy period of exposure per tick."""

    def __init__(self, period_s: float, plane_half_size_m: float) -> None:
        self.period_s = period_s
        self.plane_half_size_m = plane_half_size_m
        self.first_fall_s: float | None = None
        self.first_off_terrain_s: float | None = None
        self.fall_segment = ExcitingSegment.NONE
        self.segment_ticks: Counter[ExcitingSegment] = Counter()

    def record(self, tick: RecordedTick, position_terrain_m: NDArray[np.floating]) -> None:
        """Consume a tick and its terrain-frame base position (3,) in metres."""
        segment = ExcitingSegment(tick.exciting_segment or ExcitingSegment.NONE)
        self.segment_ticks[segment] += 1
        if self.first_off_terrain_s is None and _is_off_terrain(
            position_terrain_m, self.plane_half_size_m
        ):
            self.first_off_terrain_s = tick.elapsed_s
        if self.first_fall_s is None and tick.truth[RECORDED_COLUMN_BY_NAME["fall"]] > 0.5:
            self.first_fall_s = tick.elapsed_s
            self.fall_segment = segment

    def metadata(self) -> EpisodeMetadata:
        """Return sidecar fields, with event times and segment exposure in seconds."""
        return {
            "t_fall": self.first_fall_s,
            "t_off_terrain": self.first_off_terrain_s,
            "fall_after_off_terrain": (
                self.first_fall_s is not None
                and self.first_off_terrain_s is not None
                and self.first_fall_s > self.first_off_terrain_s
            ),
            "fall_segment": self.fall_segment.name,
            "segment_seconds": {
                segment.name: tick_count * self.period_s
                for segment, tick_count in sorted(self.segment_ticks.items())
            },
        }
