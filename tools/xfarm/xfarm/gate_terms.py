"""xfarm 3.0: reward terms the suite gate checks but the starter task never trains for.

The suite gate fails a policy for (in order of how often, on the 2026-11-04 board):
torque > 80 % of available for > 0.1 s, self-collision / trunk contact, falls, and the
dash for leaving the lane. The starter task's 25 reward terms train none of these, and
xfarm 0.3 / 2.0 mapped the section-6 terms ``self_collision``, ``joint_limits`` and
``mech_power`` to ``None`` (a warning, never applied). ``apply_gate_terms`` adds them to
the task, plus two gate-matching terms:

  self_collision   number of leg-leg / leg-trunk contact sensors firing (section 6, -1.0)
  joint_limits     leg joint-position limit excess (section 6, -1.0)
  mech_power       sum |tau * qdot| over all 16 joints (section 6, -5e-5)
  torque_headroom  starter-kit ``torque_reserve`` shoulder on ALL 16 joints (wheels
                   included): 0 below u0, ((u - u0) / (1 - u0))^2 above, u = |tau| / available.
                   u0 = 0.75 sits below the gate's 0.80 (the kit's default 0.90 is above it).
  heading_hold     sin^2 of the heading change since the last turn command, while the command
                   is straight and fast: the dash fails on yaw drift, which no term trained.

config.yaml (all optional; ``gate_terms: false`` switches the layer off):
    gate_terms:
      torque_headroom: {weight: -1.0, u0: 0.75}
      heading_hold: {weight: -1.0, v_start: 1.0, v_end: 2.0}
      self_collision: {weight: -1.0}          # section-6 weights apply on top (reward_preset)
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

LEGS = ("FL", "FR", "RL", "RR")
LEG_JOINTS = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
# collision geoms of a leg that can reach a neighbour, and the neighbour pairs
_LEG_GEOMS = ("thigh_collision1", "calf_collision2", "calf_collision3", "wheel_collision")
_NEIGHBOURS = (("FL", "FR"), ("RL", "RR"), ("FL", "RL"), ("FR", "RR"))
SELF_PAIRS = tuple(
    (f"{a}_{g}", f"{b}_{h}") for a, b in _NEIGHBOURS for g in _LEG_GEOMS for h in _LEG_GEOMS
) + tuple((f"{leg}_{g}", "trunk_collision") for leg in LEGS for g in _LEG_GEOMS[1:])

DEFAULTS: dict[str, dict[str, Any]] = {
    "self_collision": {"weight": -1.0},
    "joint_limits": {"weight": -1.0},
    "mech_power": {"weight": -5.0e-5},
    "torque_headroom": {"weight": -1.0, "u0": 0.75},
    "heading_hold": {"weight": -1.0, "v_start": 1.0, "v_end": 2.0},
}


def settings(exp: dict) -> dict[str, dict[str, Any]] | None:
    """Resolved per-term settings, or None when the layer is switched off."""
    raw = exp.get("gate_terms", True)
    if raw is False:
        return None
    raw = raw if isinstance(raw, dict) else {}
    out = {}
    for name, d in DEFAULTS.items():
        over = raw.get(name, {})
        if over is False:
            continue
        out[name] = {**d, **(over if isinstance(over, dict) else {"weight": float(over)})}
    return out


# ----------------------------------------------------------------------------- terms
def _spec_with_self_pairs(spec_fn):
    """Robot spec plus explicit contact pairs (module level so it pickles)."""
    spec = spec_fn()
    for g1, g2 in SELF_PAIRS:
        spec.add_pair(geomname1=g1, geomname2=g2, condim=1)
    return spec


def self_contact(env, sensor_names: tuple[str, ...]):
    """Number of self-contact sensors firing this step (0 = clean)."""
    import torch
    total = torch.zeros(env.num_envs, device=env.device)
    for name in sensor_names:
        total += (env.scene[name].data.found > 0).any(-1).float()
    return total


def mech_power(env, normalize_by_speed: bool = False, command_name: str = "twist"):
    data = env.scene["robot"].data
    raw = (data.qfrc_actuator * data.joint_vel).abs().sum(-1)
    if not normalize_by_speed:
        return raw
    v_ref = env.command_manager.get_command(command_name)[:, 0].clamp(min=1.0)
    return raw / v_ref


class HeadingHold:
    """sin^2(heading - reference) while the command is straight and fast; the reference is
    reset at episode start and whenever a turn (|wz cmd| > 0.05 or |vy cmd| > 0.2) is asked."""

    def __init__(self, cfg, env):
        import torch
        self.ref = torch.zeros(env.num_envs, device=env.device)
        self.init = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.init[:] = False
        else:
            self.init[env_ids] = False

    def __call__(self, env, command_name: str = "twist", v_start: float = 1.0, v_end: float = 2.0):
        import torch
        heading = env.scene["robot"].data.heading_w
        cmd = env.command_manager.get_command(command_name)
        turning = (cmd[:, 2].abs() > 0.05) | (cmd[:, 1].abs() > 0.2)
        fresh = ~self.init | turning
        self.ref = torch.where(fresh, heading, self.ref)
        self.init |= True
        gate = ((cmd[:, 0] - v_start) / max(v_end - v_start, 1e-6)).clamp(0.0, 1.0)
        return gate * (~turning).float() * torch.sin(heading - self.ref) ** 2


# ----------------------------------------------------------------------------- apply
def _starter_term(rewards: dict, name: str):
    """A function from the starter kit's reward module, found through the task's own terms
    (the module that defines them), so no package path is hard-coded here."""
    import importlib
    for term in rewards.values():
        mod = getattr(getattr(term, "func", None), "__module__", "") or ""
        if not mod.startswith("mjlab"):
            f = getattr(importlib.import_module(mod), name, None)
            if f is not None:
                return f
    raise LookupError(f"no '{name}' in the task's reward modules")


def apply_gate_terms(env_cfg: Any, exp: dict) -> list[str]:
    """Add the gate terms to ``env_cfg`` (in place). Returns warnings."""
    s = settings(exp)
    if s is None:
        return []
    try:
        from mjlab.envs import mdp as mjlab_mdp
        from mjlab.managers.reward_manager import RewardTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg
        from mjlab.sensor import ContactMatch, ContactSensorCfg
    except Exception as e:  # noqa: BLE001 - CI / machines without mjlab
        return [f"gate_terms: mjlab unavailable ({type(e).__name__}); not added"]
    warn: list[str] = []
    rew = env_cfg.rewards
    if "self_collision" in s:
        robot = env_cfg.scene.entities["robot"]
        env_cfg.scene.entities["robot"] = dataclasses.replace(
            robot, spec_fn=functools.partial(_spec_with_self_pairs, robot.spec_fn))
        sensors = [ContactSensorCfg(
            name=f"self_{a}_{b}",
            primary=ContactMatch(mode="subtree", pattern=f"{a}_thigh_link", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern=f"{b}_thigh_link", entity="robot"),
            fields=("found",), reduce="none") for a, b in _NEIGHBOURS]
        sensors += [ContactSensorCfg(
            name=f"self_{leg}_trunk",
            primary=ContactMatch(mode="subtree", pattern=f"{leg}_calf_link", entity="robot"),
            secondary=ContactMatch(mode="geom", pattern="trunk_collision", entity="robot"),
            fields=("found",), reduce="none") for leg in LEGS]
        env_cfg.scene.sensors = tuple(env_cfg.scene.sensors or ()) + tuple(sensors)
        rew["self_collision"] = RewardTermCfg(func=self_contact, weight=s["self_collision"]["weight"],
                                              params={"sensor_names": tuple(x.name for x in sensors)})
    from .rewards_map import s6_speed_fixes

    s6 = s6_speed_fixes(exp)
    if "joint_limits" in s:
        rew["joint_limits"] = RewardTermCfg(func=mjlab_mdp.joint_pos_limits, weight=s["joint_limits"]["weight"],
                                            params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)})
    if "mech_power" in s:
        norm_mp = bool(s["mech_power"].get("normalize_by_speed", s6["normalize_mech_power"] if s6 else False))
        mp_params = {"normalize_by_speed": True, "command_name": "twist"} if norm_mp else {}
        rew["mech_power"] = RewardTermCfg(func=mech_power, weight=s["mech_power"]["weight"], params=mp_params)
    if "torque_headroom" in s:
        try:
            torque_reserve = _starter_term(rew, "torque_reserve")
            legs_only = bool(s["torque_headroom"].get("legs_only", s6["legs_only_headroom"] if s6 else False))
            jnames = LEG_JOINTS if legs_only else (".*",)
            rew["torque_headroom"] = RewardTermCfg(
                func=torque_reserve, weight=s["torque_headroom"]["weight"],
                params={"u0": float(s["torque_headroom"]["u0"]),
                        "asset_cfg": SceneEntityCfg("robot", joint_names=jnames)})
        except Exception as e:  # noqa: BLE001 - an older starter kit without the term
            warn.append(f"gate_terms.torque_headroom: starter-kit torque_reserve unavailable ({e})")
    if "heading_hold" in s:
        h = s["heading_hold"]
        rew["heading_hold"] = RewardTermCfg(func=HeadingHold, weight=h["weight"],
                                            params={"v_start": float(h["v_start"]), "v_end": float(h["v_end"])})
    return warn
