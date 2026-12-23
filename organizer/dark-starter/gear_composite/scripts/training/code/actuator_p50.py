"""Mirrored P50 quadratic leg actuator torque-speed curve for 16-DoF wheeled-legged platform.

Exact motoring & braking symmetric envelope (all four quadrants, |tau| <= tau_p50(|omega|)):
  - Hip & Thigh (gear_mult = 1.0):
      tau_hip(|w|) = max(0.0, min(38.71, 53.34 - 0.9759*|w| - 0.04997*w^2))
      plateau = 38.71 Nm, corner = 9.9361 rad/s, zero-torque root = 24.3349 rad/s.
  - Knee / Calf (gear_mult = 2.0):
      tau_knee(|w|) = 2.0 * tau_hip(2.0 * |w|)
      plateau = 77.42 Nm, corner = 4.9681 rad/s, zero-torque root = 12.1674 rad/s.
  - Wheels are kept completely separate (linear DC motor law, 14 Nm / 45 rad/s).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

HIP_PLATEAU_NM: float = 38.71
HIP_POLY_A: float = 53.34
HIP_POLY_B: float = 0.9759
HIP_POLY_C: float = 0.04997
HIP_ZERO_TORQUE_RAD_S: float = (
    -HIP_POLY_B + math.sqrt(HIP_POLY_B * HIP_POLY_B + 4.0 * HIP_POLY_C * HIP_POLY_A)
) / (2.0 * HIP_POLY_C)
HIP_CORNER_RAD_S: float = (
    -HIP_POLY_B + math.sqrt(HIP_POLY_B * HIP_POLY_B + 4.0 * HIP_POLY_C * (HIP_POLY_A - HIP_PLATEAU_NM))
) / (2.0 * HIP_POLY_C)

KNEE_REDUCTION: float = 2.0
KNEE_PLATEAU_NM: float = HIP_PLATEAU_NM * KNEE_REDUCTION
KNEE_ZERO_TORQUE_RAD_S: float = HIP_ZERO_TORQUE_RAD_S / KNEE_REDUCTION
KNEE_CORNER_RAD_S: float = HIP_CORNER_RAD_S / KNEE_REDUCTION


def p50_leg_torque_limit(
    vel: torch.Tensor,
    gear_mult: torch.Tensor | float = 1.0,
    force_limit: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Compute symmetric P50 torque limit |tau_max(vel)| >= 0 (vectorized, NaN-safe).

    When ``force_limit`` is provided (e.g. from motor-strength DR), scales the entire
    envelope proportionally by ``force_limit / (gear_mult * HIP_PLATEAU_NM)``.
    """
    vel_safe = torch.nan_to_num(vel, nan=0.0, posinf=1e3, neginf=-1e3)
    w_m = torch.abs(vel_safe) * gear_mult
    poly = HIP_POLY_A - HIP_POLY_B * w_m - HIP_POLY_C * (w_m * w_m)
    tau_base = gear_mult * torch.clamp(poly, min=0.0, max=HIP_PLATEAU_NM)
    if force_limit is not None:
        fl = (
            force_limit
            if isinstance(force_limit, torch.Tensor)
            else torch.as_tensor(force_limit, dtype=tau_base.dtype, device=tau_base.device)
        )
        scale = torch.clamp(fl / (gear_mult * HIP_PLATEAU_NM), min=0.0)
        return tau_base * scale
    return tau_base


def clip_mirrored_p50_torque(
    torque: torch.Tensor,
    vel: torch.Tensor,
    gear_mult: torch.Tensor | float = 1.0,
    force_limit: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Clip desired leg torque symmetrically into [-tau_p50(|vel|), +tau_p50(|vel|)]."""
    lim = p50_leg_torque_limit(vel, gear_mult=gear_mult, force_limit=force_limit)
    t_safe = torch.nan_to_num(torque, nan=0.0, posinf=1e4, neginf=-1e4)
    return torch.clamp(t_safe, min=-lim, max=lim)


def build_mjlab_mirrored_p50_actuator_cls():
    """Return ``(MirroredP50LegActuatorCfg, MirroredP50LegActuator)`` for mjlab fused control law.

    Lazy-imports mjlab so CPU-only tests and TorchScript export never require mjlab/warp.
    """
    from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg
    from mjlab.actuator.pd_actuator import pd_torque

    @dataclass(kw_only=True)
    class MirroredP50LegActuatorCfg(DcMotorActuatorCfg):
        """Symmetric 4-quadrant mirrored P50 quadratic leg actuator."""

        gear_mult: float = 1.0

        def build(self, entity, target_ids, target_names):
            return MirroredP50LegActuator(self, entity, target_ids, target_names)

    class MirroredP50LegActuator(DcMotorActuator):
        param_names = (*DcMotorActuator.param_names, "quad_gear_mult")

        @staticmethod
        def control_law(params, cmd):
            torque = pd_torque(params["stiffness"], params["damping"], cmd)
            return clip_mirrored_p50_torque(
                torque=torque,
                vel=cmd.vel,
                gear_mult=params["quad_gear_mult"],
                force_limit=params["force_limit"],
            )

        def __init__(self, cfg, entity, target_ids, target_names):
            super().__init__(cfg, entity, target_ids, target_names)
            self.quad_gear_mult = None

        def initialize(self, mj_model, model, data, device):
            super().initialize(mj_model, model, data, device)
            num_envs = data.nworld
            num_joints = len(self._target_names)
            self.quad_gear_mult = torch.full(
                (num_envs, num_joints),
                float(self.cfg.gear_mult),
                dtype=torch.float32,
                device=device,
            )

    return MirroredP50LegActuatorCfg, MirroredP50LegActuator
