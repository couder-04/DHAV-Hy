"""Extra privileged observation groups for the methods that need them.

Both groups live next to ``actor`` and ``critic`` in the observation dict and
are never read by the deployed policy, so the deploy contract and the critic
width (and with it every warm start) are unchanged.

  aux_targets   supervision for the concurrent estimator's extra heads
                (Ji et al. 2022 estimate foot height and contact probability
                next to the base velocity):
                  wheel_contact    4   1 if the wheel touches the ground
                  wheel_clearance  4   wheel bottom above the terrain [m]
  env_factors   the environment parameters an RMA teacher encodes (Kumar et
                al. 2021 encode mass, COM, motor strength and friction, not the
                robot's state). Every entry is a ratio to the nominal model or a
                scaled physical value, so all are O(1):
                  trunk mass / nominal, trunk COM offset x/y/z (x10)       4
                  wheel sliding / torsional / rolling friction (scaled)     3
                  wheel radius / nominal, per wheel                        4
                  supply voltage factor, mean torque-constant factor        2
                  leg kp / kd scale, wheel kd scale                         3
                  leg / wheel joint friction and damping / nominal          4

  mpc_state     what the reduced-order controller plans from (``adapt.mpc``):
                command, true base velocities, gravity, wheel speeds, wheel
                friction, robot mass ratio, supply voltage factor
  terrain_type  each env's terrain column, so DAgger can ask the expert that
                was trained on that terrain

The motor and gain factors are recorded by the ``adapt.s2r`` events when they
draw them; without those events they read 1.
"""

from __future__ import annotations

import numpy as np
import torch

from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

WHEEL_RADIUS_M = 0.086
WHEEL_GEOMS = r".*_wheel_collision"
LEG_JOINTS = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
WHEEL_JOINTS = (".*_wheel_joint",)
FOOT_CONTACT_SENSOR = "wheels_ground_contact"
FOOT_PATCH_SENSOR = "foot_terrain_patch"
PATCH_CENTRE = 4  # centre cell of the 3 x 3 patch under each axle

FACTOR_KEYS = ("k_v", "k_tau", "leg_kp", "leg_kd", "wheel_kd")
# 1 mass + 3 COM + 3 friction + 4 radii + 5 factors + 4 joint dynamics
ENV_FACTORS_DIM = 20
AUX_CONTACT_DIM = 4
AUX_CLEARANCE_DIM = 4


# --- FACTORS RECORDED BY THE S2R EVENTS ---
def record_factor(env, key: str, env_ids: torch.Tensor, values: torch.Tensor) -> None:
    """Store a per-env randomisation factor where ``env_factors`` can read it."""
    store = env.__dict__.setdefault("_adapt_factors", {})
    if key not in store:
        store[key] = torch.ones(env.num_envs, device=env.device)
    store[key][env_ids] = values.reshape(len(env_ids), -1).mean(-1)


def _factor(env, key: str) -> torch.Tensor:
    store = env.__dict__.get("_adapt_factors", {})
    if key in store:
        return store[key]
    return torch.ones(env.num_envs, device=env.device)


# --- MODEL FIELDS ---
def _field(env, name: str, ids: torch.Tensor) -> torch.Tensor:
    """Per-env values of a model field at entity ``ids`` -> [num_envs, len(ids), ...]."""
    value = getattr(env.sim.model, name)
    host_ndim = np.asarray(getattr(env.sim.mj_model, name)).ndim
    if value.dim() > host_ndim:  # leading world axis
        value = value[:, ids]
        if value.shape[0] != env.num_envs:
            value = value.expand(env.num_envs, *value.shape[1:])
        return value
    return value[ids].unsqueeze(0).expand(env.num_envs, *value[ids].shape)


def _nominal(env, name: str, ids: torch.Tensor) -> torch.Tensor:
    host = np.asarray(getattr(env.sim.mj_model, name))
    return torch.as_tensor(host[ids.cpu().numpy()], dtype=torch.float32, device=env.device)


# --- AUX TARGETS ---
def wheel_contact(env, sensor_name: str = FOOT_CONTACT_SENSOR) -> torch.Tensor:
    return (env.scene[sensor_name].data.found > 0).float()


def wheel_clearance(env, sensor_name: str = FOOT_PATCH_SENSOR) -> torch.Tensor:
    """Axle height above the terrain under it, minus the wheel radius [m]."""
    heights = env.scene[sensor_name].data.heights  # [B, wheels, patch cells]
    return (heights[..., PATCH_CENTRE] - WHEEL_RADIUS_M).clamp(-0.1, 1.0)


def aux_targets_group() -> ObservationGroupCfg:
    return ObservationGroupCfg(
        terms={
            "wheel_contact": ObservationTermCfg(func=wheel_contact),
            "wheel_clearance": ObservationTermCfg(func=wheel_clearance),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )


# --- ENV FACTORS ---
class env_factors:
    """Physical parameters of each env (see the module docstring)."""

    def __init__(self, cfg, env) -> None:
        robot = env.scene["robot"]
        idx = robot.indexing
        p = cfg.params
        self.trunk = idx.body_ids[:1]
        self.wheel_geoms = idx.geom_ids[p["wheel_cfg"].geom_ids]
        self.leg_dofs = idx.joint_v_adr[p["leg_cfg"].joint_ids]
        self.wheel_dofs = idx.joint_v_adr[p["wheel_joint_cfg"].joint_ids]
        self.trunk_mass0 = _nominal(env, "body_mass", self.trunk)
        self.radius0 = _nominal(env, "geom_size", self.wheel_geoms)[:, 0]
        self.dyn0 = {
            (field, part): _nominal(env, field, dofs).mean().clamp(min=1e-6)
            for field in ("dof_frictionloss", "dof_damping")
            for part, dofs in (("leg", self.leg_dofs), ("wheel", self.wheel_dofs))
        }

    def __call__(self, env, wheel_cfg, leg_cfg, wheel_joint_cfg) -> torch.Tensor:
        mass = _field(env, "body_mass", self.trunk)[:, 0] / self.trunk_mass0
        com = _field(env, "body_ipos", self.trunk)[:, 0] * 10.0
        fric = _field(env, "geom_friction", self.wheel_geoms).mean(1)
        fric = fric * torch.tensor([1.0, 30.0, 200.0], device=env.device)
        radius = _field(env, "geom_size", self.wheel_geoms)[..., 0] / self.radius0
        dyn = [
            _field(env, field, dofs).mean(1) / self.dyn0[(field, part)]
            for field in ("dof_frictionloss", "dof_damping")
            for part, dofs in (("leg", self.leg_dofs), ("wheel", self.wheel_dofs))
        ]
        factors = [_factor(env, k) for k in FACTOR_KEYS]
        return torch.cat(
            [mass.unsqueeze(-1), com, fric, radius, torch.stack(factors + dyn, dim=-1)], dim=-1
        )


def env_factors_group() -> ObservationGroupCfg:
    return ObservationGroupCfg(
        terms={
            "env_factors": ObservationTermCfg(
                func=env_factors,
                params={
                    "wheel_cfg": SceneEntityCfg("robot", geom_names=(WHEEL_GEOMS,)),
                    "leg_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS),
                    "wheel_joint_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINTS),
                },
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )


# --- DAGGER ROUTING ---
def terrain_type(env) -> torch.Tensor:
    """Terrain column of each env (curriculum terrain), -1 on a plain plane."""
    terrain = getattr(env.scene, "terrain", None)
    types = getattr(terrain, "terrain_types", None) if terrain is not None else None
    if types is None:
        return torch.full((env.num_envs, 1), -1.0, device=env.device)
    return types.float().unsqueeze(-1)


def terrain_type_group() -> ObservationGroupCfg:
    return ObservationGroupCfg(
        terms={"terrain_type": ObservationTermCfg(func=terrain_type)},
        concatenate_terms=True,
        enable_corruption=False,
    )


def _mpc_state_group() -> ObservationGroupCfg:
    from adapt.mpc import mpc_state_group  # adapt.mpc imports this module

    return mpc_state_group()


# --- ENTRY POINT ---
GROUPS = {
    "aux_targets": aux_targets_group,
    "env_factors": env_factors_group,
    "mpc_state": _mpc_state_group,
    "terrain_type": terrain_type_group,
}
METHOD_GROUPS = {
    "estimator": ("aux_targets",),
    "rma_teacher": ("env_factors",),
    "rma_adapt": ("env_factors",),
    "ppo_expert": ("mpc_state",),
    "mpc_expert": ("mpc_state",),
    # the student learns the estimator heads; its teachers read mpc_state
    "dagger_mpc": ("aux_targets", "mpc_state", "terrain_type"),
    "dagger_ppo": ("aux_targets", "mpc_state", "terrain_type"),
}


def add_groups(env_cfg, method: str) -> None:
    """Add the privileged groups ``method`` needs to an env cfg, in place."""
    for name in METHOD_GROUPS.get(method, ()):
        env_cfg.observations[name] = GROUPS[name]()
