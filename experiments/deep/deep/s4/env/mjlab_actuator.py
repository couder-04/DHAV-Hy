"""The dyno leg actuator for mjlab: official PD law clipped by our mirrored leg curve (M1.4).

Needs mjlab (S4 environment `envs/s4`); import only there. The law is
tau = kp (q* - q) + kd (w* - w), clipped to +-s_t tau_curve(|w| / s_w), where s_t and s_w hold
the knee multipliers (x2 torque, /2 speed) times the per-robot motor scales (k_t, voltage).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import mujoco_warp
import torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg, pd_torque
from mjlab.entity import Entity

from deep.s4.env.actuator_curves import leg_curve_nm


@dataclass(kw_only=True)
class DynoLegActuatorCfg(IdealPdActuatorCfg):
    """Leg actuator config with the curve multipliers of its joints.

    ``curve_torque_multiplier`` 2 and ``curve_speed_multiplier`` 0.5 for knees, 1 and 1 for
    hips and thighs.
    """

    curve_torque_multiplier: float
    curve_speed_multiplier: float

    def build(
        self, entity: Entity, target_ids: list[int], target_names: list[str]
    ) -> DynoLegActuator:
        """Create the actuator for the matched joints."""
        return DynoLegActuator(self, entity, target_ids, target_names)


class DynoLegActuator(IdealPdActuator[DynoLegActuatorCfg]):
    """PD law with the dyno torque-speed clip, mirrored on braking."""

    param_names = (*IdealPdActuator.param_names, "curve_torque_scale", "curve_speed_scale")

    @staticmethod
    def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
        """Return float (num_envs, joint_count) torques (N m) for one physics step."""
        torque_nm = pd_torque(params["stiffness"], params["damping"], cmd)
        curve_speed_rad_s = cmd.vel.abs() / params["curve_speed_scale"]
        limit_nm = params["curve_torque_scale"] * leg_curve_nm(curve_speed_rad_s)
        return torch.clamp(torque_nm, -limit_nm, limit_nm)

    def initialize(
        self,
        mj_model: mujoco.MjModel,
        model: mujoco_warp.Model,
        data: mujoco_warp.Data,
        device: str,
    ) -> None:
        """Create the per-robot curve scales (motor randomisation multiplies them)."""
        super().initialize(mj_model, model, data, device)
        shape = (data.nworld, len(self._target_names))
        self.curve_torque_scale = torch.full(
            shape, self.cfg.curve_torque_multiplier, dtype=torch.float, device=device
        )
        self.curve_speed_scale = torch.full(
            shape, self.cfg.curve_speed_multiplier, dtype=torch.float, device=device
        )
