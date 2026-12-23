"""Leg actuators for mjlab: PD with mirrored dyno or evaluator DC torque limits.

Needs mjlab (S4 environment `envs/s4`); import only there. The law is
tau = kp (q* - q) + kd (w* - w), clipped to +-s_t tau_curve(|w| / s_w), where s_t and s_w hold
the knee multipliers (x2 torque, /2 speed) times the per-robot motor scales (k_t, voltage).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import mujoco_warp
import torch
from mjlab.actuator import DcMotorActuator, DcMotorActuatorCfg
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg, pd_torque
from mjlab.entity import Entity
from mujoco import MjSpec  # pyright: ignore[reportAttributeAccessIssue]

from deep.s4.env.actuator_curves import leg_curve_nm, wheel_dc_limits_nm
from deep.s4.env.config import WheelSpeedCapModel


@dataclass(kw_only=True)
class EvaluatorDcLegActuatorCfg(DcMotorActuatorCfg):
    """The mjlab DC clip with its live effort cap as the only torque limit."""

    def build(
        self, entity: Entity, target_ids: list[int], target_names: list[str]
    ) -> EvaluatorDcLegActuator:
        """Create the DC actuator for the matched leg joints."""
        return EvaluatorDcLegActuator(self, entity, target_ids, target_names)


class EvaluatorDcLegActuator(DcMotorActuator[EvaluatorDcLegActuatorCfg]):
    """Use mjlab's DC law, including per-robot force and velocity limits."""

    def edit_spec(self, spec: MjSpec, target_names: list[str]) -> None:
        """Let the software clip apply the live cap, which can exceed the nominal cap."""
        super().edit_spec(spec, target_names)
        for actuator in self._mjs_actuators:
            actuator.ctrllimited = False
            actuator.forcelimited = False


@dataclass(kw_only=True)
class CappedWheelActuatorCfg(DcMotorActuatorCfg):
    """DC wheel actuator with a live symmetric target cap."""

    cap_model: WheelSpeedCapModel
    start_rad_s: float

    def build(
        self, entity: Entity, target_ids: list[int], target_names: list[str]
    ) -> CappedWheelActuator:
        """Create the wheel actuator with the selected torque model."""
        return CappedWheelActuator(self, entity, target_ids, target_names)


class CappedWheelActuator(DcMotorActuator[CappedWheelActuatorCfg]):
    """Clip wheel servo targets and apply the selected motor law at physics rate."""

    param_names = (*DcMotorActuator.param_names, "target_cap_rad_s", "driving_cap_rad_s")

    @staticmethod
    def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
        """Return float (robots, wheels) torques (N m) for one physics step."""
        cap_rad_s = params["target_cap_rad_s"]
        target_rad_s = cmd.velocity_target.clamp(-cap_rad_s, cap_rad_s)
        torque_nm = params["damping"] * (target_rad_s - cmd.vel) + cmd.effort_target
        lower_nm, upper_nm = wheel_dc_limits_nm(
            cmd.vel,
            params["saturation_effort"],
            params["velocity_limit_motor"],
            params["driving_cap_rad_s"],
        )
        force_limit_nm = params["force_limit"]
        return torque_nm.clamp(lower_nm, upper_nm).clamp(-force_limit_nm, force_limit_nm)

    def initialize(
        self,
        mj_model: mujoco.MjModel,
        model: mujoco_warp.Model,
        data: mujoco_warp.Data,
        device: str,
    ) -> None:
        """Allocate live cap parameters before mjlab binds the fused actuator group."""
        super().initialize(mj_model, model, data, device)
        shape = (data.nworld, len(self._target_names))
        self.target_cap_rad_s = torch.full(shape, self.cfg.start_rad_s, device=device)
        self.driving_cap_rad_s = torch.full(shape, float("inf"), device=device)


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
