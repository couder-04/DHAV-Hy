"""Collection-runner hooks that drive one straight sprint and record its gait per tick."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from deep.data.collection.actuators import EpisodeActuator
from deep.data.collection.episode_hooks import ScriptComplete
from deep.data.collection.episode_parts import RecordedTick
from deep.data.collection.episode_world import EpisodeWorld
from deep.s1.frame_layout import WHEEL_JOINTS
from deep.s2.targets import RECORDED_HEAD_NAMES, WHEEL_NAMES
from deep.s3.harness.command_wrapper import clip_stick, ramp

TRUTH_INDEX = {name: index for index, name in enumerate(RECORDED_HEAD_NAMES)}
LEG_JOINT_INDICES = [index for index in range(16) if index not in WHEEL_JOINTS]


@dataclass(frozen=True, kw_only=True)
class SprintScript:
    """One sprint: stand, ramp to the target speed, hold until the duration ends.

    Stand time (1 s) and ramp rate (2 m/s^2) default to the S3 v6 timing
    (``deep.s3.harness.timeline.Timing``).
    """

    target_speed_m_s: float
    duration_s: float
    stand_s: float = 1.0
    ramp_m_s2: float = 2.0
    command_lower: tuple[float, float, float] = (-1e9, -1e9, -1e9)
    command_upper: tuple[float, float, float] = (1e9, 1e9, 1e9)


class SprintHooks:
    """Provide the sprint stick and record legs, wheels, speed and contacts each tick."""

    def __init__(self, script: SprintScript) -> None:
        self.script = script
        self.command_values = np.zeros(3)
        self.samples: list[dict] = []

    def bind(self, world: EpisodeWorld, actuator: EpisodeActuator) -> None:
        """Receive the collection world before the evaluator runs."""
        self.world, self.actuator = world, actuator

    def command(self, elapsed_s: float) -> NDArray[np.float64]:
        """Return the clipped (3,) stick in m/s, m/s, rad/s; end the episode at the duration."""
        script = self.script
        if elapsed_s >= script.duration_s - 1e-9:
            raise ScriptComplete
        speed_m_s = ramp(0.0, script.target_speed_m_s, script.ramp_m_s2, elapsed_s - script.stand_s)
        self.command_values = clip_stick(
            (speed_m_s, 0.0, 0.0), script.command_lower, script.command_upper
        )
        return self.command_values

    def record(self, tick: RecordedTick, applied_action: NDArray[np.floating]) -> None:
        """Capture one policy tick of the physical state (the action is not needed)."""
        scene = self.world.scene
        position_rad = scene.data.qpos[np.asarray(scene.index.qpos_idx)]
        speed_rad_s = scene.joint_speed_rad_s()
        self.samples.append(
            {
                "time_s": tick.elapsed_s,
                "command": self.command_values.copy(),
                "joint_position_rad": np.asarray(position_rad)[LEG_JOINT_INDICES],
                "joint_speed_rad_s": speed_rad_s[LEG_JOINT_INDICES],
                "wheel_speed_rad_s": speed_rad_s[list(WHEEL_JOINTS)],
                "base_speed_m_s": float(tick.truth[TRUTH_INDEX["vx_com"]]),
                "contact": [tick.truth[TRUTH_INDEX[f"contact_{wheel}"]] for wheel in WHEEL_NAMES],
                "fall": bool(tick.truth[TRUTH_INDEX["fall"]]),
            }
        )

    def trace(self) -> dict[str, NDArray]:
        """Return the recorded arrays.

        Returns
        -------
        dict
            ``time_s`` (tick_count,) s; ``command`` (tick_count, 3);
            ``joint_position_rad`` and ``joint_speed_rad_s`` (tick_count, 12)
            for hip, thigh, knee of FL, FR, RL, RR; ``wheel_speed_rad_s``
            (tick_count, 4); ``base_speed_m_s`` (tick_count,) forward speed of
            the centre of mass; ``contact`` (tick_count, 4) wheel-ground flags;
            ``fall`` bool (tick_count,).
        """
        if not self.samples:
            raise ValueError("sprint returned no ticks")
        return {
            key: np.asarray([sample[key] for sample in self.samples]) for key in self.samples[0]
        }
