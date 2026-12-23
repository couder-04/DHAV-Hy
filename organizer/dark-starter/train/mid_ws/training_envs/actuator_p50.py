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
HIP_ZERO_TORQUE_RAD_S: float = (-HIP_POLY_B + math.sqrt(HIP_POLY_B * HIP_POLY_B + 4.0 * HIP_POLY_C * HIP_POLY_A)) / (
    2.0 * HIP_POLY_C
)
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
            out = clip_mirrored_p50_torque(
                torque=torque,
                vel=cmd.vel,
                gear_mult=params["quad_gear_mult"],
                force_limit=params["force_limit"],
            )
            if "stop_soft" in params:
                # H14 (6 Dec) "soft stop": a real knee loses stiffness at its straight-leg stop. Between q1 and q2 the
                # calf actuator torque ramps from 1x down to a per-robot factor s in [lo, 1] (q2 = the -0.86 stop).
                ramp = torch.clamp((cmd.pos - params["stop_q1"]) / (params["stop_q2"] - params["stop_q1"]), 0.0, 1.0)
                out = out * (1.0 - params["calf_mask"] * ramp * (1.0 - params["stop_soft"]))
            return out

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
            import os as _os

            _lo = _os.environ.get("SF_STOP_SOFT_LO", "").strip()
            if _lo:
                lo = float(_lo)
                q1 = float(_os.environ.get("SF_STOP_SOFT_Q1", "-0.92"))
                q2 = float(_os.environ.get("SF_STOP_SOFT_Q2", "-0.86"))
                mask = (
                    torch.tensor(
                        [1.0 if n.endswith("_calf_joint") else 0.0 for n in self._target_names],
                        dtype=torch.float32,
                        device=device,
                    )
                    .expand(num_envs, num_joints)
                    .contiguous()
                )
                g = torch.Generator(device="cpu").manual_seed(1234)
                s_env = lo + (1.0 - lo) * torch.rand((num_envs, 1), generator=g)
                self.stop_soft = s_env.to(device).expand(num_envs, num_joints).contiguous()
                self.calf_mask = mask
                self.stop_q1 = torch.full((num_envs, num_joints), q1, dtype=torch.float32, device=device)
                self.stop_q2 = torch.full((num_envs, num_joints), q2, dtype=torch.float32, device=device)
                type(self).param_names = (
                    (*type(self).param_names, "stop_soft", "calf_mask", "stop_q1", "stop_q2")
                    if "stop_soft" not in type(self).param_names
                    else type(self).param_names
                )
                print(
                    f"[p50] soft stop ON for {int(mask[0].sum().item())} calf joints: s~U[{lo:g},1], ramp {q1:g}->{q2:g}",
                    flush=True,
                )

    return MirroredP50LegActuatorCfg, MirroredP50LegActuator
