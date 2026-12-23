"""Draw piecewise-constant episode commands and clamp driver speed."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike, NDArray

from deep.s0.physics import TOP_SPEED_M_S, max_speed_m_s

COMMAND_LOWER_BOUNDS = np.array([-2.0, -1.5, -2.0])
COMMAND_UPPER_BOUNDS = np.array([TOP_SPEED_M_S, 1.5, 2.0])
TOP_SPEED_SHARE = 0.5
TOP_SPEED_FRACTION = 0.8
MEAN_HOLD_S = 4.0
UNIFORM_HOLD_RANGE_S = (2.0, 6.0)

type CommandVector = NDArray[np.float64]
type CommandSegment = tuple[float, CommandVector, CommandVector]


@dataclass(frozen=True)
class CommandSchedule:
    """Configure the raw command distribution and hold durations.

    Independent commands use a high-speed mixture up to the reference
    speed. Conditional commands use the same mixture up to the world's
    speed limit. Uniform and driver modes sample their command boxes
    uniformly. Driver mode intersects the trained range with the shared
    command bounds.
    """

    mode: str = "independent"
    hold: str = "exponential"
    driver_range: tuple[ArrayLike, ArrayLike] | None = None

    def build(
        self, world_parameters: Mapping[str, float], duration_s: float, rng: Generator
    ) -> list[CommandSegment]:
        """Draw command segments using the caller's random stream.

        Parameters
        ----------
        world_parameters : Mapping[str, float]
            World parameters used to calculate the driver's speed limit.
        duration_s : float
            Episode duration in seconds.
        rng : numpy.random.Generator
            Random stream to advance in segment order.

        Returns
        -------
        list of tuple
            Each segment contains its start time in seconds, raw command,
            and driver command. Both are float64 vectors of shape (3,),
            ordered as forward speed (m/s), lateral speed (m/s), and yaw
            rate (rad/s). The driver receives a copy with forward speed
            clamped.

        Raises
        ------
        ValueError
            Driver mode was selected without a trained command range.
        """
        speed_limit_m_s = max_speed_m_s(world_parameters)
        lower_bounds, upper_bounds = self._resolve_bounds()
        segments = []
        start_s = 0.0
        while start_s < duration_s:
            if self.mode in ("uniform", "driver"):
                raw_command = rng.uniform(lower_bounds, upper_bounds)
            else:
                top_speed_m_s = speed_limit_m_s if self.mode == "conditional" else TOP_SPEED_M_S
                raw_command = _draw_speed_mixture(rng, top_speed_m_s)
            driver_command = raw_command.copy()
            driver_command[0] = np.clip(driver_command[0], COMMAND_LOWER_BOUNDS[0], speed_limit_m_s)
            segments.append((start_s, raw_command, driver_command))
            if self.hold == "uniform":
                start_s += rng.uniform(*UNIFORM_HOLD_RANGE_S)
            else:
                start_s += rng.exponential(MEAN_HOLD_S)
        return segments

    def _resolve_bounds(self) -> tuple[CommandVector, CommandVector]:
        if self.mode != "driver":
            return COMMAND_LOWER_BOUNDS, COMMAND_UPPER_BOUNDS
        if self.driver_range is None:
            raise ValueError("mode 'driver' needs the driver's range")
        lower_bounds, upper_bounds = self.driver_range
        return (
            np.maximum(COMMAND_LOWER_BOUNDS, lower_bounds),
            np.minimum(COMMAND_UPPER_BOUNDS, upper_bounds),
        )


def _draw_speed_mixture(rng: Generator, top_speed_m_s: float) -> CommandVector:
    if rng.random() < TOP_SPEED_SHARE:
        forward_speed_m_s = rng.uniform(TOP_SPEED_FRACTION * top_speed_m_s, top_speed_m_s)
    else:
        forward_speed_m_s = rng.uniform(COMMAND_LOWER_BOUNDS[0], top_speed_m_s)
    lateral_speed_m_s = rng.uniform(COMMAND_LOWER_BOUNDS[1], COMMAND_UPPER_BOUNDS[1])
    yaw_rate_rad_s = rng.uniform(COMMAND_LOWER_BOUNDS[2], COMMAND_UPPER_BOUNDS[2])
    return np.array([forward_speed_m_s, lateral_speed_m_s, yaw_rate_rad_s])
