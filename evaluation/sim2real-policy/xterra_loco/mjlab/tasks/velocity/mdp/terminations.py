"""Custom termination functions for xTerra velocity tracking."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def bad_root_state(
    env: ManagerBasedRlEnv,
    max_ang_vel: float = 50.0,
    max_lin_vel: float = 15.0,
    max_joint_vel: float = 300.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
    """Terminate envs whose base velocity is outside healthy dynamics.

    Finite-garbage counterpart to ``nan_detection``: a contact-solver escape
    leaves qvel FINITE but absurd (|w_xy| 1e2..1e4 rad/s), which passes the NaN
    guard and the trunk-contact termination, then accrues quadratic velocity
    penalties for the rest of the episode (returns ~-4e4 -> value loss ~1e9).

    Thresholds sit in the decade-wide gap between legitimate dynamics and
    solver escapes (measured 1e2..5e4 rad/s). Legit motion is NOT bounded by
    steady locomotion (~5 rad/s): a policy tumbling down 0.5 m stairs
    transiently hits 20-30+ rad/s in raw qvel, and a 20 rad/s bound killed
    ~100% of stair warm-start episodes mid-tumble. Monitor
    ``Episode_Termination/bad_root_state``; a sustained non-zero rate means a
    new solver trap or a threshold clipping real motion again.

    Reads the free-joint slice of RAW ``qvel`` (lin world + ang body), not the
    ``root_link_*_vel`` properties: those derive from ``cvel``, which mjlab
    leaves one physics substep STALE at termination-eval time, so a
    last-substep escape would slip a full control step past a cvel-based guard.
    """
    asset: Entity = env.scene[asset_cfg.name]
    v_adr = asset.data.indexing.free_joint_v_adr
    if v_adr.numel() == 0:  # fixed-base entity: fall back to derived vel
        ang = torch.linalg.norm(asset.data.root_link_ang_vel_b, dim=-1)
        lin = torch.linalg.norm(asset.data.root_link_lin_vel_b, dim=-1)
        root_finite = torch.isfinite(ang) & torch.isfinite(lin)
    else:
        qvel = asset.data.data.qvel[:, v_adr]  # (N, 6)
        lin = torch.linalg.norm(qvel[:, 0:3], dim=-1)
        ang = torch.linalg.norm(qvel[:, 3:6], dim=-1)
        root_finite = torch.isfinite(qvel).all(dim=-1)
    bad = (ang > max_ang_vel) | (lin > max_lin_vel)

    # Joint-level escapes + non-finite state: a wheel/calf wedged in stair
    # geometry can spin to 1e3+ rad/s while the ROOT stays healthy (invisible
    # to the bounds above), then overflow to NaN, which passes BOTH the ±100
    # obs clip (clamp(NaN)=NaN) and these magnitude comparisons (NaN compares
    # False), permanently poisoning the env. 300 rad/s is far above the wheel's
    # ~138 rad/s drag-terminal speed and any legitimate leg motion; terminating
    # on ANY non-finite joint state resets the env the same step.
    jv = asset.data.joint_vel
    jp = asset.data.joint_pos
    bad |= (jv.abs() > max_joint_vel).any(dim=-1)
    state_finite = (
        root_finite & torch.isfinite(jv).all(dim=-1) & torch.isfinite(jp).all(dim=-1)
    )
    bad |= ~state_finite
    return bad


def leg_crossing(
    env: "ManagerBasedRlEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=("FL_wheel", "FR_wheel", "RL_wheel", "RR_wheel")
    ),
    min_sep: float = 0.08,
) -> torch.Tensor:
    """Terminate if front or rear left-right wheel separation crosses below a floor."""
    from mjlab.utils.lab_api.math import quat_apply_inverse

    asset: Entity = env.scene[asset_cfg.name]
    names = list(asset.body_names)
    ids = [names.index(n) for n in asset_cfg.body_names]
    pos = asset.data.body_link_pos_w[:, ids, :]
    root = asset.data.root_link_pos_w[:, None, :]
    quat = asset.data.root_link_quat_w[:, None, :].expand(-1, len(ids), 4)
    rel = quat_apply_inverse(
        quat.reshape(-1, 4), (pos - root).reshape(-1, 3)
    ).view(-1, len(ids), 3)
    front = rel[:, 0, 1] - rel[:, 1, 1]
    rear = rel[:, 2, 1] - rel[:, 3, 1]
    return torch.minimum(front, rear) < min_sep
