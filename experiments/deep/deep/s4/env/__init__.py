"""S4 robot environment: actuator curves and settings (pure torch); mjlab parts in submodules.

`deep.s4.env.mjlab_actuator` and `deep.s4.env.mjlab_config` import mjlab and run only in the
S4 environment (`envs/s4`).
"""

from deep.s4.env.actuator_curves import (
    joint_torque_limits_nm,
    leg_curve_nm,
    leg_torque_limits_nm,
    wheel_torque_limits_nm,
)
from deep.s4.env.config import WHEEL_ACTION_BOUND, S4EnvConfig
from deep.s4.env.state_builder import S4StateBuilder, SimulatorReading, TickContext
from deep.s4.env.trackers import OverloadRunTracker

__all__ = [
    "WHEEL_ACTION_BOUND",
    "OverloadRunTracker",
    "S4EnvConfig",
    "S4StateBuilder",
    "SimulatorReading",
    "TickContext",
    "joint_torque_limits_nm",
    "leg_curve_nm",
    "leg_torque_limits_nm",
    "wheel_torque_limits_nm",
]
