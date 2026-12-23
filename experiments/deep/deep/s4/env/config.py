"""Settings of the S4 robot environment that do not need mjlab (M1.4).

Official actuator (organisers, 14 Nov; Pipeline page s4-st-out): legs tau = kp (q* - q) - kd qdot
with kp 40, kd 1; wheels tau = kd_w (w* - w) with kd_w 0.5; wheel targets clipped to +-45 rad/s;
leg targets q* = q0 + s a with s 0.125 (hip), 0.25 (thigh, calf); wheel targets w* = 5 a.
The robot files are read at run time from `robot_xml_path`; they are never copied here.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from deep.s1.frame_layout import FRAME_PERIOD_S

LEG_STIFFNESS_NM_RAD = 40.0  # official kp
LEG_DAMPING_NM_S_RAD = 1.0  # official kd (K1, D86: no damping shim)
WHEEL_DAMPING_NM_S_RAD = 0.5  # official wheel kd
WHEEL_TARGET_CLIP_RAD_S = 45.0  # official +-45 clip
HIP_ACTION_SCALE_RAD = 0.125  # s4-st-out
THIGH_CALF_ACTION_SCALE_RAD = 0.25  # s4-st-out
WHEEL_ACTION_SCALE_RAD_S = 5.0  # s4-st-out
PHYSICS_TIMESTEP_S = 0.0005  # s4-st-out: the PD law runs at 2 kHz
WHEEL_ACTION_BOUND = WHEEL_TARGET_CLIP_RAD_S / WHEEL_ACTION_SCALE_RAD_S  # 9: a = 9 gives 45 rad/s


@dataclass(frozen=True, kw_only=True)
class S4EnvConfig:
    """Robot, actuator and timing settings of the S4 environment.

    Attributes
    ----------
    robot_xml_path : Path
        The robot MJCF (organisers' files, read in place). Required.
    default_joint_positions_rad : tuple[float, ...]
        q0 per joint in policy order (16, wheels 0). Required: comes with the deploy file.
    integrator : Literal["euler", "implicitfast"]
        mjlab's integrator. Required: the organisers' MJCF uses RK4, which MuJoCo Warp
        does not offer.
    self_clearance_margin_m : float
        Geom margin (with an equal gap, so no force) up to which near self-contacts are
        reported, for the minimum self clearance. Required (the organisers query 0.10 m).
    leg_action_bound : float
        Bound B of the leg actions, a = B tanh(z). Required: no design value.
    """

    robot_xml_path: Path
    default_joint_positions_rad: tuple[float, ...]
    integrator: Literal["euler", "implicitfast"]
    self_clearance_margin_m: float
    leg_action_bound: float
    leg_stiffness_nm_rad: float = LEG_STIFFNESS_NM_RAD
    leg_damping_nm_s_rad: float = LEG_DAMPING_NM_S_RAD
    wheel_damping_nm_s_rad: float = WHEEL_DAMPING_NM_S_RAD
    wheel_target_clip_rad_s: float = WHEEL_TARGET_CLIP_RAD_S
    physics_timestep_s: float = PHYSICS_TIMESTEP_S
    policy_period_s: float = FRAME_PERIOD_S  # 50 Hz

    def __post_init__(self) -> None:
        """Check the joint count and that the policy period is whole physics steps."""
        if len(self.default_joint_positions_rad) != 16:
            raise ValueError("default_joint_positions_rad needs 16 values in policy order")
        if abs(self.decimation * self.physics_timestep_s - self.policy_period_s) > 1e-9:
            raise ValueError("policy_period_s must be a whole number of physics steps")

    @property
    def decimation(self) -> int:
        """Physics steps per policy tick (40 at 2 kHz and 50 Hz)."""
        return round(self.policy_period_s / self.physics_timestep_s)
