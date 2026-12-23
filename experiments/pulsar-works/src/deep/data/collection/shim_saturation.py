"""Count policy ticks where the driver shim's shifted leg target is clipped (Q1, D109).

The shim reproduces the driver's own damping only while nothing clips the
shifted command. Two clips break it: the evaluator's per-joint target clamp
(``target_lo`` / ``target_hi``) and the actuator's torque-speed limit. Both
are checked at the policy tick with the joint state of that tick; the
evaluator applies the torque limit at physics rate, so this is the tick
sample of it.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from deep.s4.commands.bands import SPEED_BAND_LOWER_EDGES_M_S, SPEED_BAND_NAMES


def speed_band_of(speed_m_s: float) -> int:
    """Return the D77 band index of |speed| (an edge belongs to the band above it)."""
    return int(np.searchsorted(SPEED_BAND_LOWER_EDGES_M_S[1:], abs(speed_m_s), side="right"))


@dataclass
class ShimSaturation:
    """Per-episode clip counts of the shifted leg command.

    ``ticks_by_band`` counts saturated ticks by the commanded forward speed
    band of that tick; ``max_command_m_s`` is the largest |commanded vx|.
    """

    target_clamp_ticks: int = 0
    torque_clip_ticks: int = 0
    saturated_ticks: int = 0
    max_command_m_s: float = 0.0
    ticks_by_band: list[int] = field(default_factory=lambda: [0] * len(SPEED_BAND_NAMES))

    def check(
        self,
        runtime: Any,  # noqa: ANN401 (organiser PolicyRuntime)
        joint_targets: NDArray[np.floating],
        joint_state: tuple[NDArray[np.floating], NDArray[np.floating]],
        command_speed_m_s: float,
    ) -> None:
        """Record one tick.

        Parameters
        ----------
        runtime
            The driver runtime with the shim's plant gains installed
            (``kp``, ``kd``, ``per_joint_kind``, ``actuator.limits``,
            optional ``default_joint_pos`` / ``target_lo`` / ``target_hi``).
        joint_targets
            float (16,) corrected position offsets (rad, legs) and wheel
            speeds (rad/s) in joint order, before the default pose is added.
        joint_state
            float (16,) joint positions (rad) and speeds (rad/s), joint order.
        command_speed_m_s
            The commanded forward speed of this tick (m/s).
        """
        position_rad, speed_rad_s = joint_state
        is_leg = np.asarray(runtime.per_joint_kind) == "position"
        joint_count = len(joint_targets)
        default_rad = np.asarray(getattr(runtime, "default_joint_pos", np.zeros(joint_count)))
        lower = np.asarray(getattr(runtime, "target_lo", np.full(joint_count, -np.inf)))
        upper = np.asarray(getattr(runtime, "target_hi", np.full(joint_count, np.inf)))
        target_rad = default_rad + joint_targets
        is_clamped = is_leg & ((target_rad < lower) | (target_rad > upper))
        clamped_rad = np.clip(target_rad, lower, upper)
        torque_nm = runtime.kp * (clamped_rad - position_rad) - runtime.kd * speed_rad_s
        lower_nm, upper_nm = runtime.actuator.limits(speed_rad_s)
        is_torque_clipped = is_leg & ((torque_nm < lower_nm) | (torque_nm > upper_nm))
        self.max_command_m_s = max(self.max_command_m_s, abs(command_speed_m_s))
        self.target_clamp_ticks += int(is_clamped.any())
        self.torque_clip_ticks += int(is_torque_clipped.any())
        if is_clamped.any() or is_torque_clipped.any():
            self.saturated_ticks += 1
            self.ticks_by_band[speed_band_of(command_speed_m_s)] += 1

    def metadata(self) -> dict[str, Any]:
        """Episode flag and counts saved with the shim's gain set."""
        return {
            "shim_saturated": self.saturated_ticks > 0,
            "shim_saturated_ticks": self.saturated_ticks,
            "shim_target_clamp_ticks": self.target_clamp_ticks,
            "shim_torque_clip_ticks": self.torque_clip_ticks,
            "shim_saturated_ticks_by_band": dict(
                zip(SPEED_BAND_NAMES, self.ticks_by_band, strict=True)
            ),
            "shim_max_command_m_s": self.max_command_m_s,
        }
