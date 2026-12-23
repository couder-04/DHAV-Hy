"""Mirrored P50 quadratic leg actuator for the DHAV-1W legs.

The organiser's fit to the dyno data for the hip/thigh actuator (2026-11-21),
joint side::

    tau(w) = min( 38.71,  53.34 - 0.9759 w - 0.04997 w^2),  0 <= w <= 24.3 rad/s

The knee is the same actuator behind a 2:1 reduction -- "for knee just multiply
the torques by two and divide speed by 2" -- so tau_knee(w) = 2 tau_hip(2 w),
carried here by ``gear_mult``. Braking is the motoring curve flipped (organiser,
2026-11-29), giving one symmetric envelope over all four quadrants::

    |tau| <= tau_p50(|w|)

This curve is what the evaluation applies, so it replaces the linear
``DcMotorActuator`` droop on the legs. Wheels are not covered: the dyno curve is
for the leg actuators only and no wheel motor model was published.

Keep the constants here in step with ``sim/copykit/actuator_curve.py``, the
NumPy/Torch source of truth used by the recorders and benches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

HIP_PLATEAU_NM: float = 38.71
HIP_POLY_A: float = 53.34
HIP_POLY_B: float = 0.9759
HIP_POLY_C: float = 0.04997
# Speeds where the quadratic meets the plateau and where it reaches zero torque.
HIP_CORNER_RAD_S: float = (
    -HIP_POLY_B
    + math.sqrt(HIP_POLY_B**2 + 4.0 * HIP_POLY_C * (HIP_POLY_A - HIP_PLATEAU_NM))
) / (2.0 * HIP_POLY_C)
HIP_ZERO_TORQUE_RAD_S: float = (
    -HIP_POLY_B + math.sqrt(HIP_POLY_B**2 + 4.0 * HIP_POLY_C * HIP_POLY_A)
) / (2.0 * HIP_POLY_C)

KNEE_GEAR_MULT: float = 2.0
KNEE_PLATEAU_NM: float = HIP_PLATEAU_NM * KNEE_GEAR_MULT
KNEE_CORNER_RAD_S: float = HIP_CORNER_RAD_S / KNEE_GEAR_MULT
KNEE_ZERO_TORQUE_RAD_S: float = HIP_ZERO_TORQUE_RAD_S / KNEE_GEAR_MULT


def p50_leg_torque_limit(
    vel: torch.Tensor,
    gear_mult: torch.Tensor | float = 1.0,
    force_limit: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Symmetric P50 torque limit |tau_max(vel)| >= 0 (vectorised, NaN-safe).

    ``force_limit`` (e.g. from motor-strength DR) scales the whole envelope by
    ``force_limit / (gear_mult * HIP_PLATEAU_NM)``, so a cfg whose effort limit
    is the plateau leaves the measured curve untouched.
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
    """Clip leg torque into [-tau_p50(|vel|), +tau_p50(|vel|)]."""
    lim = p50_leg_torque_limit(vel, gear_mult=gear_mult, force_limit=force_limit)
    t_safe = torch.nan_to_num(torque, nan=0.0, posinf=1e4, neginf=-1e4)
    return torch.clamp(t_safe, min=-lim, max=lim)


def build_mjlab_mirrored_p50_actuator_cls():
    """Return ``(MirroredP50LegActuatorCfg, MirroredP50LegActuator)``.

    Imported lazily so CPU-only tests and TorchScript export never pull in
    mjlab or warp.
    """
    from mjlab.actuator.dc_actuator import DcMotorActuator, DcMotorActuatorCfg
    from mjlab.actuator.pd_actuator import pd_torque

    @dataclass(kw_only=True)
    class MirroredP50LegActuatorCfg(DcMotorActuatorCfg):
        """Symmetric 4-quadrant mirrored P50 quadratic leg actuator."""

        gear_mult: float = 1.0
        rated_effort_limit: float | None = None
        """Actuator rating the deploy contract quotes (40 / 80 N.m).

        ``effort_limit`` has to be the measured plateau because mjlab seeds
        ``force_limit`` from it and the envelope scales by
        ``force_limit / plateau``. This field keeps the organiser's locked
        rating available for the deploy writer, which would otherwise publish
        the plateau as the joint's effort limit.
        """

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
            self.quad_gear_mult = torch.full(
                (data.nworld, len(self._target_names)),
                float(self.cfg.gear_mult),
                dtype=torch.float32,
                device=device,
            )

    return MirroredP50LegActuatorCfg, MirroredP50LegActuator
