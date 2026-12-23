"""Apply observation errors and delays and translate policy history layouts."""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from deep.s0.parameters import DELAY_PARAMETER_NAMES, WORLD_PARAMETERS_BY_NAME
from deep.s1.frame_layout import WHEEL_JOINTS

WHEEL_INDICES = list(WHEEL_JOINTS)


def timing_on(
    world_parameters: Mapping[str, float], *, is_delay_always_enabled: bool = False
) -> dict[str, float]:
    """Use nominal timing and sensing values when the corresponding errors are off."""
    names = [
        "cmd_delay_ms",
        "obs_delay_ms",
        "jitter_ms",
        "drop_p",
        "loop_rate",
        "smoothing",
        "gyro_bias",
        "grav_bias",
        "joint_zero",
        "play",
        "flex",
    ]
    if is_delay_always_enabled:
        names = [name for name in names if name not in DELAY_PARAMETER_NAMES]
    effective_parameters = dict(world_parameters)
    if world_parameters["errors_on"] < 0.5:
        for name in names:
            effective_parameters[name] = WORLD_PARAMETERS_BY_NAME[name].nominal_value
        effective_parameters["grav_lag_s"], effective_parameters["rounding"] = 0.0, 0.0
    return effective_parameters


class Sensors:
    """Model bias, drift, lag, joint play and noise in consecutive policy frames."""

    def __init__(
        self, world_parameters: Mapping[str, float], rng: np.random.Generator, period_s: float
    ) -> None:
        self.is_enabled = world_parameters["errors_on"] > 0.5
        self.rng, self.period_s = rng, period_s
        self.gyro_bias_rad_s = rng.uniform(-1, 1, 3) * world_parameters["gyro_bias"]
        self.gyro_walk_rad_s = np.zeros(3)
        self.gravity_bias = rng.uniform(-1, 1, 3) * world_parameters["grav_bias"]
        self.gravity_lag_s = world_parameters["grav_lag_s"]
        self.joint_zero_rad = rng.uniform(-1, 1, 16) * world_parameters["joint_zero"]
        self.joint_zero_rad[WHEEL_INDICES] = 0.0
        self.rounding_rad = world_parameters["rounding"]
        self.joint_play_rad = world_parameters["play"]
        self.flex_rad_per_nm = world_parameters["flex"]
        self.filtered_gravity: NDArray[np.floating] | None = None
        self.last_joint_position_rad: NDArray[np.floating] | None = None

    def __call__(
        self, frame: NDArray[np.floating], joint_torque_nm: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        """Return a noisy (60,) observation with the input frame dtype.

        The channels have the policy's encoded units. Joint torque is
        a floating-point (16,) vector in N m in policy order.
        """
        if not self.is_enabled:
            return frame.copy()
        noisy_frame = frame.copy()
        self.gyro_walk_rad_s += self.rng.normal(0, 0.0005, 3)
        noisy_frame[3:6] += 0.25 * (
            self.gyro_bias_rad_s + self.gyro_walk_rad_s + self.rng.uniform(-0.2, 0.2, 3)
        )
        gravity = frame[6:9] + self.gravity_bias + self.rng.uniform(-0.05, 0.05, 3)
        weight = 1.0 if self.gravity_lag_s <= 0 else min(1.0, self.period_s / self.gravity_lag_s)
        self.filtered_gravity = (
            gravity
            if self.filtered_gravity is None
            else self.filtered_gravity + weight * (gravity - self.filtered_gravity)
        )
        noisy_frame[6:9] = self.filtered_gravity / (np.linalg.norm(self.filtered_gravity) + 1e-9)
        noisy_frame[9:25] = self._joint_reading(frame[9:25], joint_torque_nm)
        wheel_position_columns = 9 + np.array(WHEEL_INDICES)
        noisy_frame[wheel_position_columns] = frame[wheel_position_columns]
        noisy_frame[25:41] += 0.05 * self.rng.uniform(-0.5, 0.5, 16)
        return noisy_frame

    def _joint_reading(
        self, joint_position_rad: NDArray[np.floating], joint_torque_nm: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        position_rad = (
            joint_position_rad
            + self.joint_zero_rad
            + self.flex_rad_per_nm * joint_torque_nm
            + self.rng.uniform(-0.01, 0.01, 16)
        )
        if self.last_joint_position_rad is None:
            self.last_joint_position_rad = position_rad.copy()
        has_moved = np.abs(position_rad - self.last_joint_position_rad) > self.joint_play_rad
        self.last_joint_position_rad = np.where(
            has_moved, position_rad, self.last_joint_position_rad
        )
        if self.rounding_rad <= 0:
            return self.last_joint_position_rad
        return np.round(self.last_joint_position_rad / self.rounding_rad) * self.rounding_rad


class Delays:
    """Hold delayed observations and interpolate commands with per-tick jitter."""

    def __init__(
        self, world_parameters: Mapping[str, float], rng: np.random.Generator, period_s: float
    ) -> None:
        self.rng, self.period_s = rng, period_s
        self.obs_delay_ticks = int(round(world_parameters["obs_delay_ms"] / 1000 / period_s))
        self.obs_delay_fraction = 0.0
        if world_parameters.get("fractional_observation_delay", 0):
            delay_ticks = world_parameters["obs_delay_ms"] / 1000 / period_s
            self.obs_delay_ticks = int(delay_ticks)
            self.obs_delay_fraction = delay_ticks - self.obs_delay_ticks
        self.drop_probability = world_parameters["drop_p"]
        self.leg_delay_ms = world_parameters["cmd_delay_ms"]
        self.wheel_delay_ms = world_parameters.get("wheel_delay_ms", self.leg_delay_ms / 2)
        self.jitter_ms = world_parameters["jitter_ms"]
        self.smoothing, self.wheel_gain = (
            world_parameters["smoothing"],
            world_parameters["wheel_gain"],
        )
        self.frames: list[NDArray[np.floating]] = []
        self.actions: deque[NDArray[np.floating]] = deque(maxlen=64)
        self.last_given_frame: NDArray[np.floating] | None = None
        self.smoothed_action: NDArray[np.floating] | None = None

    def frame(self, frame: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return the delayed (60,) observation, reusing the last frame on drops."""
        self.frames.append(frame)
        delayed_frame = self.frames[max(0, len(self.frames) - 1 - self.obs_delay_ticks)]
        if self.obs_delay_fraction:
            older_frame = self.frames[max(0, len(self.frames) - 2 - self.obs_delay_ticks)]
            delayed_frame = (
                1 - self.obs_delay_fraction
            ) * delayed_frame + self.obs_delay_fraction * older_frame
        if self.last_given_frame is not None and self.rng.random() < self.drop_probability:
            delayed_frame = self.last_given_frame
        self.last_given_frame = delayed_frame
        return delayed_frame

    def action(self, sent_action: NDArray[np.floating]) -> NDArray[np.floating]:
        """Return the smoothed, delayed (16,) action in the input floating dtype."""
        action = sent_action.copy()
        self.smoothed_action = (
            action
            if self.smoothed_action is None
            else self.smoothing * self.smoothed_action + (1 - self.smoothing) * action
        )
        action = self.smoothed_action.copy()
        action[WHEEL_INDICES] *= self.wheel_gain
        self.actions.append(action)
        delayed_action = action.copy()
        jitter_ms = self.rng.uniform(0, self.jitter_ms)
        for indices, delay_ms in (
            (slice(None), self.leg_delay_ms),
            (WHEEL_INDICES, self.wheel_delay_ms),
        ):
            delay_ticks = (delay_ms + jitter_ms) / 1000 / self.period_s
            whole_ticks = int(np.floor(delay_ticks))
            fraction = delay_ticks - np.floor(delay_ticks)
            newer = self.actions[max(0, len(self.actions) - 1 - whole_ticks)]
            older = self.actions[max(0, len(self.actions) - 2 - whole_ticks)]
            delayed_action[indices] = ((1 - fraction) * newer + fraction * older)[indices]
        return delayed_action

    @property
    def effective_observation_delay_ms(self) -> float:
        """Return the interpolated observation latency in milliseconds."""
        return 1000 * (self.obs_delay_ticks + self.obs_delay_fraction) * self.period_s

    @property
    def mean_command_delay_ms(self) -> float:
        """Return the nominal leg command delay plus mean jitter in milliseconds."""
        return self.leg_delay_ms + self.jitter_ms / 2


@dataclass(frozen=True, kw_only=True)
class PolicyHistoryLayout:
    """Translate the evaluator's flat input into and out of observation frames."""

    history_ticks: int
    frame_width: int
    has_pose_command: bool
    is_term_major: bool

    def blocks(self) -> list[tuple[int, int]]:
        """Return each term's offset and width in the flat term-major input."""
        widths = [3, 3, 3, 16, 16, 16] + ([3] if self.has_pose_command else [])
        offset, blocks = 0, []
        for width in widths:
            blocks.append((offset, width))
            offset += self.history_ticks * width
        return blocks

    def newest(self, policy_input: NDArray[np.floating]) -> NDArray[np.floating]:
        """Extract the latest (frame_width,) observation in the input dtype."""
        if self.is_term_major:
            return np.concatenate(
                [
                    policy_input[offset : offset + self.history_ticks * width].reshape(
                        self.history_ticks, width
                    )[-1]
                    for offset, width in self.blocks()
                ]
            )
        return policy_input[: self.frame_width].copy()

    def rebuild(self, history: NDArray[np.floating]) -> NDArray[np.floating]:
        """Flatten (history_ticks, frame_width) oldest-first frames in policy order."""
        if not self.is_term_major:
            return history[::-1].reshape(-1)
        terms, start_column = [], 0
        for _, width in self.blocks():
            terms.append(history[:, start_column : start_column + width].reshape(-1))
            start_column += width
        return np.concatenate(terms)
