"""Sim-to-real event terms the base task does not model.

Two class-based mjlab event terms, both drawn per episode (``mode="reset"``)
and both acting on the live actuator parameter tensors. After mjlab fuses the
DC-motor groups those tensors are slice views of the fused group's tensors
(``mjlab/actuator/fused_group.py``), so every write below is an in-place
indexed assignment; rebinding an attribute would silently detach it.

  motor_envelope  DC-motor envelope per robot and per joint:
                    tau_sat  = sat_0   * k_tau * k_V
                    tau_cap  = cap_0   * k_tau
                    v_nl     = v_nl0   * k_V
                  k_tau (per joint) is the torque-constant / thermal spread,
                  k_V (one per robot) the supply voltage: battery charge and
                  sag. A DC motor's stall torque (Kt V / R) and its no-load
                  speed (V / Ke) both scale with V; the continuous cap is the
                  driver's current limit and scales with Kt only.
  leg_pd_gains    kp / kd scaling on the position-controlled leg groups only.
                  mjlab's dr.pd_gains takes actuator ids that index the
                  entity's spec actuators while it walks ``asset.actuators``
                  (the groups), so it cannot be scoped to "legs" reliably;
                  this term selects groups by their target joint names.
"""

from __future__ import annotations

import re

import torch

from adapt.privileged import record_factor

_DC_FIELDS = ("saturation_effort", "velocity_limit_motor", "force_limit")
LEG_JOINT_RE = r".*_(hip|thigh|calf)_joint"


def _env_ids(env, env_ids) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device)
    return env_ids.to(env.device, dtype=torch.long)


def _uniform(lo_hi: tuple[float, float], shape, device) -> torch.Tensor:
    lo, hi = lo_hi
    return torch.rand(shape, device=device) * (hi - lo) + lo


def _actuators(env, asset_name: str, pattern: str | None, fields: tuple[str, ...]):
    """Actuator groups carrying ``fields`` whose targets all match ``pattern``."""
    acts = []
    for act in env.scene[asset_name].actuators:
        if not all(getattr(act, f, None) is not None for f in fields):
            continue
        if pattern is not None and not all(re.fullmatch(pattern, n) for n in act.target_names):
            continue
        acts.append(act)
    return acts


# --- MOTOR ENVELOPE ---
class motor_envelope:
    def __init__(self, cfg, env) -> None:
        asset_name = cfg.params.get("asset_name", "robot")
        self._acts = _actuators(env, asset_name, None, _DC_FIELDS)
        if not self._acts:
            raise ValueError("motor_envelope: no DC-motor actuator groups on the robot")
        # Nominal values, captured once (the live tensors are what we overwrite).
        self._nominal = [{f: getattr(a, f).clone() for f in _DC_FIELDS} for a in self._acts]

    def __call__(
        self,
        env,
        env_ids: torch.Tensor | None,
        strength_range: tuple[float, float] = (0.9, 1.1),
        voltage_range: tuple[float, float] = (0.85, 1.05),
        asset_name: str = "robot",
    ) -> None:
        ids = _env_ids(env, env_ids)
        k_v = _uniform(voltage_range, (len(ids), 1), env.device)
        k_taus = []
        for act, nom in zip(self._acts, self._nominal):
            k_tau = _uniform(strength_range, (len(ids), len(act.target_names)), env.device)
            act.saturation_effort[ids] = nom["saturation_effort"][ids] * k_tau * k_v
            act.force_limit[ids] = nom["force_limit"][ids] * k_tau
            act.velocity_limit_motor[ids] = nom["velocity_limit_motor"][ids] * k_v
            k_taus.append(k_tau)
        record_factor(env, "k_v", ids, k_v)
        record_factor(env, "k_tau", ids, torch.cat(k_taus, dim=-1))


# --- LEG PD GAINS ---
class leg_pd_gains:
    def __init__(self, cfg, env) -> None:
        asset_name = cfg.params.get("asset_name", "robot")
        pattern = cfg.params.get("joint_pattern", LEG_JOINT_RE)
        self._acts = _actuators(env, asset_name, pattern, ("default_stiffness", "default_damping"))
        if not self._acts:
            raise ValueError(f"leg_pd_gains: no PD actuator group whose joints all match {pattern!r}")

    def __call__(
        self,
        env,
        env_ids: torch.Tensor | None,
        kp_range: tuple[float, float] = (0.9, 1.1),
        kd_range: tuple[float, float] = (0.75, 1.25),
        asset_name: str = "robot",
        joint_pattern: str = LEG_JOINT_RE,
    ) -> None:
        ids = _env_ids(env, env_ids)
        kp_scales, kd_scales = [], []
        for act in self._acts:
            shape = (len(ids), len(act.target_names))
            kp_scale = _uniform(kp_range, shape, env.device)
            kd_scale = _uniform(kd_range, shape, env.device)
            act.set_gains(
                ids,
                kp=act.default_stiffness[ids] * kp_scale,
                kd=act.default_damping[ids] * kd_scale,
            )
            kp_scales.append(kp_scale)
            kd_scales.append(kd_scale)
        if joint_pattern == LEG_JOINT_RE:
            record_factor(env, "leg_kp", ids, torch.cat(kp_scales, dim=-1))
            record_factor(env, "leg_kd", ids, torch.cat(kd_scales, dim=-1))
        else:
            record_factor(env, "wheel_kd", ids, torch.cat(kd_scales, dim=-1))
