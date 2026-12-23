"""Custom observation functions for xTerra velocity tracking.

These supplement MJLab's built-in observations with xTerra-specific terms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from mjlab.entity import Entity
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp as vmdp

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass
class IjGridPatternCfg:
    """Square grid of downward rays in ``ij`` cell order (y fastest).

    mjlab's ``GridPatternCfg`` flattens with ``indexing="xy"`` (x fastest) —
    TRANSPOSED relative to the ``foot_terrain_height_history`` target and the
    sim2sim decoder viz, which both use ``indexing="ij"``. The centre cell sits
    at flat index ``patch_size**2 // 2`` either way.
    """

    patch_size: int = 3
    spacing: float = 0.10
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)

    def generate_rays(self, mj_model: Any, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        del mj_model
        half = (self.patch_size - 1) / 2.0
        line = (
            torch.arange(self.patch_size, device=device, dtype=torch.float32) - half
        ) * self.spacing
        grid_x, grid_y = torch.meshgrid(line, line, indexing="ij")
        n = self.patch_size ** 2
        offsets = torch.zeros((n, 3), device=device, dtype=torch.float32)
        offsets[:, 0] = grid_x.reshape(-1)
        offsets[:, 1] = grid_y.reshape(-1)
        direction = torch.tensor(self.direction, device=device, dtype=torch.float32)
        direction = direction / direction.norm()
        return offsets, direction.unsqueeze(0).expand(n, 3).clone()


@dataclass
class ElevatedPatternCfg:
    """Wrap any ray pattern, lifting the ray ORIGINS by ``origin_height`` [m].

    mjlab ray origins sit at the physical frame position (a foot site is
    ~2.5 cm above ground), so any terrain cell rising above the frame — a stair
    riser ahead, an uphill slope cell — starts its ray INSIDE the terrain
    volume: heightfield tiles then report their base prism (metres-wrong
    ground) and box tiles hit backfaces (clearance censored to 0).
    ``TerrainHeightSensor`` computes ``heights = frame_z - hit_z`` from the
    FRAME position, not the ray origin, so elevating the origin fixes hit
    validity without changing the clearance semantics.
    """

    inner: Any
    origin_height: float = 2.0

    def generate_rays(self, mj_model: Any, device: str) -> tuple[torch.Tensor, torch.Tensor]:
        offsets, directions = self.inner.generate_rays(mj_model, device)
        offsets = offsets.clone()
        offsets[:, 2] += self.origin_height
        return offsets, directions


def _finite(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def safe_builtin_sensor(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    return _finite(vmdp.builtin_sensor(env, sensor_name))


def safe_joint_vel_rel(env: ManagerBasedRlEnv, asset_cfg=SceneEntityCfg("robot")):
    return _finite(vmdp.joint_vel_rel(env, asset_cfg))


def safe_projected_gravity(env: ManagerBasedRlEnv, asset_cfg=SceneEntityCfg("robot")):
    return _finite(vmdp.projected_gravity(env, asset_cfg))


def safe_last_action(env: ManagerBasedRlEnv, action_name: str | None = None):
    return _finite(vmdp.last_action(env, action_name))


def safe_generated_commands(env: ManagerBasedRlEnv, command_name: str):
    return _finite(vmdp.generated_commands(env, command_name))


def safe_foot_air_time(env: ManagerBasedRlEnv, sensor_name: str):
    return _finite(vmdp.foot_air_time(env, sensor_name))


def safe_foot_contact(env: ManagerBasedRlEnv, sensor_name: str):
    return _finite(vmdp.foot_contact(env, sensor_name))


def safe_foot_contact_forces(env: ManagerBasedRlEnv, sensor_name: str):
    return _finite(vmdp.foot_contact_forces(env, sensor_name))


def safe_joint_pos_rel_without_wheel(
    env: ManagerBasedRlEnv,
    asset_cfg=SceneEntityCfg("robot"),
    wheel_joint_names: tuple[str, ...] = (".*_wheel_joint",),
    biased: bool = False,
):
    return _finite(
        joint_pos_rel_without_wheel(env, asset_cfg, wheel_joint_names, biased)
    )


def safe_height_scan(
    env: "ManagerBasedRlEnv",
    sensor_name: str,
) -> torch.Tensor:
    """``envs_mdp.height_scan`` with non-finite ray hits sanitised.

    Terrain raycasts over box-stair geometry can produce a non-finite hit
    position at a coplanar face.  The training wrapper rejects any NaN in an
    observation group, so a single bad ray would end the run.  Treat a
    non-finite height as a miss (the sensor's max distance).
    """
    h = envs_mdp.height_scan(env, sensor_name)
    sensor = env.scene[sensor_name]
    miss = float(getattr(sensor.cfg, "max_distance", 5.0))
    return torch.nan_to_num(h, nan=miss, posinf=miss, neginf=0.0)


def rma_env_params(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",)),
) -> torch.Tensor:
    """Privileged RMA environment vector ``e_t`` (10 dims).

    Layout::

        [0:8]  payload/system mass, COM in base frame, base inertia
               (from ``payload_system_privileged``)
        [8]    wheel sliding friction / 1.5
        [9]    motor-gain deviation from nominal, scaled to [-1, 1]

    These are the hidden physical properties the RMA teacher sees in Phase 1.
    The actor is trained with this vector; the adaptation module later predicts
    the same latent from proprioceptive history.
    """
    asset = env.scene[asset_cfg.name]
    payload = payload_system_privileged(env, asset_cfg)  # [B, 8]

    names = list(getattr(asset, "geom_names", ()))
    local = [i for i, n in enumerate(names) if n.endswith("_wheel_collision")]
    if local:
        gids = asset.indexing.geom_ids[local]
        fr = env.sim.model.geom_friction[:, gids, 0].mean(dim=1, keepdim=True)
        fr = fr / 1.5
    else:
        fr = torch.ones((env.num_envs, 1), device=env.device, dtype=torch.float32)

    gain = getattr(env, "_xt_motor_gain", None)
    if gain is None:
        gain = torch.zeros((env.num_envs, 1), device=env.device, dtype=torch.float32)
    else:
        gain = (gain.to(env.device) - 1.0) / 0.1
    return _finite(torch.cat((payload, fr, gain), dim=1))


def joint_pos_rel_without_wheel(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    wheel_joint_names: tuple[str, ...] = (".*_wheel_joint",),
    biased: bool = False,
) -> torch.Tensor:
    """``joint_pos_rel`` over ``asset_cfg`` with the wheel columns zeroed.

    A spinning wheel's absolute angle is unbounded and meaningless, so its
    columns are zeroed; the full 16-slot interleaved layout is kept (same order
    as ``joint_vel`` and ``actions``). Deploy contract: the controller feeds
    literal zeros in the wheel slots via ``zero_dof_pos``.

    NOTE: the observation manager applies term noise AFTER this function, so
    under corrupted training the wheel columns carry noise around zero rather
    than exact zeros — the policy is trained robust to that gap.
    """
    asset: Entity = env.scene[asset_cfg.name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    jnt_ids = asset_cfg.joint_ids
    # biased: encoder-calibration DR — actor reads joint_pos_biased, critic
    # the true positions.
    joint_pos = asset.data.joint_pos_biased if biased else asset.data.joint_pos
    jp = joint_pos[:, jnt_ids] - default_joint_pos[:, jnt_ids]

    cols = getattr(env, "_xt_wheel_zero_cols", None)
    if cols is None:
        # Resolve which columns of the sliced obs are wheel joints, once.
        if isinstance(jnt_ids, slice):
            sel_names = list(asset.joint_names)
        else:
            sel_names = [asset.joint_names[i] for i in jnt_ids]
        import re

        patterns = [re.compile(p) for p in wheel_joint_names]
        cols = [
            i
            for i, n in enumerate(sel_names)
            if any(p.fullmatch(n) for p in patterns)
        ]
        assert cols, f"no wheel joints matched {wheel_joint_names} in {sel_names}"
        env._xt_wheel_zero_cols = cols

    jp = jp.clone()
    jp[:, cols] = 0.0
    return jp


def foot_terrain_height_history(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    sensor_name: str = "foot_terrain_patch",
    history_len: int = 4,
    stride: int = 4,
) -> torch.Tensor:
    """Privileged terrain-memory **target** (supervision label for the
    estimator's terrain head).

    Per step, ``sensor_name`` (a ``TerrainHeightSensor`` with
    ``reduction="none"``, one frame per foot site FL/FR/RL/RR, a patch
    ``GridPatternCfg`` and ``ray_alignment="yaw"``) yields per-ray clearances
    ``[B, F, P]``. Ground height is ``site_z − clearance``, and the whole patch
    is expressed relative to the mean of the four under-foot (centre-cell)
    heights — offset-invariant (3×3 grid ⇒ ``4·9 = 36`` dims per frame).

    Sensor requirements:

    * pattern MUST be ``ElevatedPatternCfg(IjGridPatternCfg(...))`` — the
      elevated origin keeps rays outside terrain rising above the foot (else
      those cells read the heightfield base prism or a censored backface,
      metres wrong), and ``ij`` cell order matches the target and decoder viz.
    * MUST restrict raycasting to the terrain (``include_geom_groups=(0,)``):
      elevated origins put the whole robot under the rays, and the default
      group set includes opaque group-2 visual meshes whose trunk/thigh hits
      fake +0.3..0.7 m walls in the target.

    Ray misses are detected from the raw ``distances`` (< 0 = no hit, covering
    both the partial-miss ``max_distance`` sentinel and the all-miss
    ``frame_z`` fallback) and repaired to ground = the foot's own z.

    Known deviation: patch yaw comes from each foot SITE, not the base. Hip
    roll composed with leg pitch tilts the projected site x-axis ~±3.7° at the
    nominal pose, i.e. ≤ ~0.01 m cell-offset error at the 0.14 m corner-cell
    radius — well under the 0.10 m cell pitch.

    A ring buffer keeps the last ``(history_len−1)·stride + 1`` descriptors;
    the obs stacks ``[d_t, d_{t−stride}, …]`` newest-first
    (``history_len · F · P`` dims — 144 with the defaults). The ring advances
    once per control step (guarded by ``common_step_counter``); freshly-reset
    envs have every slot filled with the current descriptor, so a teleport
    never injects a phantom past.

    **Contract:** this term must be the LAST critic obs term and the
    estimator's ``terrain_target_dim`` must equal its width — the terrain head
    slices its target from the tail of the critic obs.
    """
    sensor = env.scene[sensor_name]
    heights = sensor.data.heights  # [B, F, P] clearance = frame_z - hit_z
    asset: Entity = env.scene[asset_cfg.name]
    site_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]  # [B, F]
    heights = torch.nan_to_num(heights, nan=0.0, posinf=0.0, neginf=0.0)
    ground = site_z.unsqueeze(-1) - heights  # [B, F, P] absolute ground z
    # Repair ray misses to ground = the foot's own z. Detect them from the RAW
    # distances (< 0 = no hit), never from the substituted clearance values,
    # which differ by miss mode (partial miss -> max_distance sentinel, a fake
    # 10 m hole; all rays of a frame missing -> frame_z, fake ground at z=0).
    miss = (sensor.data.distances < 0).view_as(heights)
    ground = torch.where(miss, site_z.unsqueeze(-1).expand_as(ground), ground)

    num_envs, num_feet, num_pts = ground.shape
    # Centre cell = under-foot height (odd-sized symmetric grid, so the
    # zero-offset ray is at index P//2); patch is relative to the mean of the
    # four under-foot heights.
    centre = ground[:, :, num_pts // 2]  # [B, F]
    mean_ground = centre.mean(dim=1).view(num_envs, 1, 1)
    d = (ground - mean_ground).reshape(num_envs, num_feet * num_pts)  # [B, F·P]

    desc_dim = d.shape[1]
    buf_len = (history_len - 1) * stride + 1
    buf = getattr(env, "_xt_foot_terrain_hist_buf", None)
    step_now = int(env.common_step_counter)
    just_reset = env.episode_length_buf <= 1
    if buf is None or buf.shape[0] != num_envs or buf.shape[1] != buf_len or buf.shape[2] != desc_dim:
        buf = d.unsqueeze(1).expand(num_envs, buf_len, desc_dim).contiguous()
        env._xt_foot_terrain_hist_buf = buf
        env._xt_foot_terrain_hist_step = step_now
    elif getattr(env, "_xt_foot_terrain_hist_step", None) != step_now:
        buf = torch.cat([d.unsqueeze(1), buf[:, :-1]], dim=1)
        if torch.any(just_reset):
            buf[just_reset] = d[just_reset].unsqueeze(1).expand(-1, buf_len, -1)
        env._xt_foot_terrain_hist_buf = buf
        env._xt_foot_terrain_hist_step = step_now
    else:
        # Repeat compute within the same control step: don't advance the ring,
        # but envs reset since the first compute still purge their history.
        if torch.any(just_reset):
            buf[just_reset] = d[just_reset].unsqueeze(1).expand(-1, buf_len, -1)

    idx = torch.arange(0, history_len * stride, stride, device=env.device)
    out = buf[:, idx, :].reshape(num_envs, history_len * desc_dim)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def payload_system_privileged(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base",)),
    mass_norm: float = 20.0,
    system_mass_norm: float = 40.0,
    com_norm: tuple[float, float, float] = (0.30, 0.20, 0.25),
    inertia_norm: float = 1.0,
) -> torch.Tensor:
    """Normalized payload/system descriptor for the CRITIC only (8 values).

    Layout and normalizers::

        [0]    applied payload mass / 20
        [1]    total system mass / 40
        [2:5]  system COM in the base body frame / (0.30, 0.20, 0.25)
        [5:8]  system principal moments / 1.0

    Read straight off the randomized MuJoCo model: the live payload path
    (``pseudo_inertia_with_zero_frac``) declares ``body_mass`` / ``body_ipos`` /
    ``body_inertia`` / ``body_iquat`` via ``requires_model_fields``, so the
    composite base body already carries the perturbed mass, COM and moments.

    "Applied payload mass" is the base body's mass ABOVE its pristine value
    (``sim.get_default_field``, the pre-randomization compiled model — not the
    live per-env array). It is SIGNED: a draw that scales the base down makes it
    negative, and nothing downstream assumes a sign.
    """
    asset: Entity = env.scene[asset_cfg.name]
    row = getattr(env, "_xt_payload_obs_row", None)
    if row is None:
        name = asset_cfg.body_names[0] if asset_cfg.body_names else "base"
        local_idx = list(asset.body_names).index(name)
        row = int(asset.indexing.body_ids[local_idx])
        env._xt_payload_obs_row = row

    model = env.sim.model
    # Pristine (pre-randomization) masses, shape [nbody]; the live arrays are
    # per-env, shape [num_envs, nbody].
    default_mass = env.sim.get_default_field("body_mass")

    base_mass = model.body_mass[:, row]                       # [B]
    payload = (base_mass - default_mass[row])[:, None] / mass_norm

    body_ids = asset.indexing.body_ids
    system_mass = model.body_mass[:, body_ids].sum(dim=1, keepdim=True)
    system_mass = system_mass / system_mass_norm

    com = model.body_ipos[:, row, :] / torch.tensor(
        com_norm, device=env.device, dtype=torch.float32
    )
    inertia = model.body_inertia[:, row, :] / inertia_norm

    return torch.cat((payload, system_mass, com, inertia), dim=1)


def rma5_phase_gait_obs(env: ManagerBasedRlEnv, command_name: str = "twist"):
    """16-d RMA5 phase clock + gait selector (8 + 8)."""
    import math
    cmd = env.command_manager.get_command(command_name)
    t = env.episode_length_buf.to(cmd.dtype) * float(env.step_dt)
    v = cmd[:, 0].abs()
    f = torch.clamp(1.5 + 0.4 * (v - 3.0), 1.5, 4.0)
    phase = (2.0 * math.pi * f * t) % (2.0 * math.pi)
    off = torch.tensor([0.0, math.pi, math.pi, 0.0], device=cmd.device, dtype=cmd.dtype)
    p = phase.unsqueeze(1) + off.unsqueeze(0)
    clock = torch.stack((torch.sin(p), torch.cos(p)), dim=-1).reshape(-1, 8)
    mode = torch.zeros((cmd.shape[0], 5), device=cmd.device, dtype=cmd.dtype)
    speed = torch.maximum(cmd[:, 0].abs(), cmd[:, 2].abs())
    idx = torch.where(speed < 0.15, 0,
                      torch.where(speed < 2.5, 1,
                                  torch.where(speed < 4.0, 2, 3)))
    idx = torch.where(cmd[:, 0].abs() < 0.15, 0, idx)
    mode[torch.arange(cmd.shape[0], device=cmd.device), idx] = 1.0
    gait = torch.cat((f.unsqueeze(1) / 4.0,
                      torch.full_like(f, 0.55).unsqueeze(1),
                      torch.full_like(f, 0.06 / 0.15).unsqueeze(1),
                      mode), dim=1)
    return torch.cat((clock, gait), dim=1)


def rma6_phase_gait_obs(env: ManagerBasedRlEnv, command_name: str = "twist"):
    """16-d phase clock + gait selector read from the RMA6 action term's own state (consistent with the legs)."""
    import math
    term = env.action_manager.get_term("RMA6")
    cmd = env.command_manager.get_command(command_name)
    dev, dt = cmd.device, cmd.dtype
    trot = torch.tensor([0.0, math.pi, math.pi, 0.0], device=dev, dtype=dt)
    gal = torch.tensor([0.0, math.pi / 2, math.pi, 1.5 * math.pi], device=dev, dtype=dt)
    g = term._gallop_used.to(dt).unsqueeze(1)
    off = trot.unsqueeze(0) * (1 - g) + gal.unsqueeze(0) * g
    p = term._phase.to(dt).unsqueeze(1) + off
    clock = torch.stack((torch.sin(p), torch.cos(p)), dim=-1).reshape(-1, 8)
    idx = torch.tensor([1, 2, 3, 4], device=dev)[term._mode.clamp(0, 3)]
    idx = torch.where(cmd[:, 0].abs() < 0.15, torch.zeros_like(idx), idx)
    mode = torch.zeros((cmd.shape[0], 5), device=dev, dtype=dt)
    mode[torch.arange(cmd.shape[0], device=dev), idx] = 1.0
    gait = torch.cat((term._f_used.to(dt).unsqueeze(1) / 4.0, term._duty_used.to(dt).unsqueeze(1),
                      term._hsw_used.to(dt).unsqueeze(1) / 0.15, mode), dim=1)
    return torch.cat((clock, gait), dim=1)
