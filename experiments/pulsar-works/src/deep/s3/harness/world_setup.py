"""Translate S3 cell settings to the collection world."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

from deep.data.collection.episode_world import EpisodeWorld
from deep.s0.parameters import WORLD_PARAMETERS
from deep.s0.physics import WHEEL_RADIUS_M
from deep.s3.harness.grid import Cell
from deep.s3.harness.timeline import Timeline


@dataclass(frozen=True)
class WorldOptions:
    """S3 world dimensions, sensor noise and seam placement."""

    plane_size_m: float = 400
    patch_length_m: float = 150
    seam_lookahead_m: float = 0.05
    sensor_noise: Literal["off", "collection", "envsuite"] = "off"
    is_fractional_observation_delay: bool = True


def parameters(cell: Cell, seed: int, options: WorldOptions) -> dict[str, float]:
    """Return nominal collection parameters overridden by the cell's settings."""
    values = {parameter.name: parameter.nominal_value for parameter in WORLD_PARAMETERS}
    if cell.payload_offset_m is not None:
        # D109 Q12: the organisers' payload CoM offset (base frame, m).
        values |= dict(
            zip(("payload_x", "payload_y", "payload_z"), cell.payload_offset_m, strict=True)
        )
    return values | {
        "seed": seed,
        "driver": 0,
        "mu": cell.grip,
        "c_r": 0.01 / WHEEL_RADIUS_M,
        "slope_deg": cell.slope_deg,
        "payload_kg": cell.payload_kg,
        "cmd_delay_ms": cell.leg_delay_ms,
        "wheel_delay_ms": cell.wheel_delay_ms,
        "obs_delay_ms": cell.observation_delay_ms,
        "fractional_observation_delay": int(options.is_fractional_observation_delay),
        "kp": cell.leg_kp,
        "leg_only_kp": 1,
        "air_cda": 0,
        "plane_half_size_m": options.plane_size_m / 2,
        "errors_on": float(options.sensor_noise == "collection"),
    }


class ScriptedWorld:
    """Attach scheduled pushes and a spatial grip seam to the collection world."""

    def __init__(self, world: EpisodeWorld, timeline: Timeline, options: WorldOptions) -> None:
        self.world, self.timeline, self.options = world, timeline, options
        self.seam_x_m: float | None = None
        cell, timing = timeline.cell, timeline.timing
        if cell.test == "T8b":
            world.scripted_push = (
                timeline.test_start_s + timing.push_offset_s,
                timing.push_duration_s,
                cell.push_delta_m_s,
                0.0 if cell.push_direction == "forward" else np.pi / 2,
            )

    def patch_crossed(self, elapsed_s: float) -> bool:
        """Update each wheel from its x coordinate and report the first crossing."""
        cell = self.timeline.cell
        if cell.test != "T4" or elapsed_s < self.timeline.test_start_s - 1e-9:
            return False
        scene = self.world.scene
        wheel_x_m = scene.data.geom_xpos[scene.wheel_geom_ids, 0]
        if self.seam_x_m is None:
            self.seam_x_m = float(max(wheel_x_m)) + self.options.seam_lookahead_m
        new_patch = (wheel_x_m >= self.seam_x_m) & (
            wheel_x_m < self.seam_x_m + self.options.patch_length_m
        )
        self.world.set_wheel_grip(
            np.where(new_patch, cell.grip * (1 - cell.grip_drop_fraction), cell.grip)
        )
        return bool(new_patch.any())
