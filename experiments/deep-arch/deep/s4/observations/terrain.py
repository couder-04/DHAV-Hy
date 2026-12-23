"""Terrain height under each wheel, a privileged critic input (D109 Q34, training only)."""

import torch
from torch import Tensor

from deep.s4.env.state_builder import SimulatorReading

WHEEL_TERRAIN_HEIGHT_SIZE = 4  # FL, FR, RL, RR


def flat_plane_wheel_terrain_height(reading: SimulatorReading) -> Tensor:
    """Return float32 (num_envs, 4) terrain height (m) under each wheel on the flat z = 0 plane.

    The mjlab scene is a flat plane for now (`MjlabReader`): rough terrain needs a height
    sensor or a height-field lookup at each wheel's x, y, which then replaces this function.
    """
    env_count = reading.base_height_m.shape[0]
    return torch.zeros(env_count, WHEEL_TERRAIN_HEIGHT_SIZE, device=reading.base_height_m.device)
