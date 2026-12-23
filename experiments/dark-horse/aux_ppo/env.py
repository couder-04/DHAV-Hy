"""Batched MJX environment for the wheeled quadruped on procedural terrain (v2).

Everything runs on the GPU in JAX; tensors cross to PyTorch with DLPack (no copy).

Per policy step (50 Hz) the env:
  1. clips the raw action to +-100 and applies an optional 1-step actuator lag,
  2. runs 4 physics substeps (200 Hz) with PD legs / velocity wheels and the official
     DC-motor torque-speed law on all 16 joints, plus push forces and grass drag,
  3. computes reward, termination (fall) and truncation (time limit / left the tile),
  4. updates the env's terrain level (promote / demote) and resets finished envs,
  5. returns observations / privileged info / aux targets for the state the policy
     will see NEXT (obs, critic_obs and aux targets are time-aligned).

Terrain: one big heightfield (terrain.py). Env i lives on tile (level_i, type_i) of it. All
terrain-dependent quantities (wheel contact, base height, knee height, height scan) are
RELATIVE to the terrain, computed with a bilinear lookup into the model's own hfield data.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import torch
from mujoco import mjx

import constants as C
import terrain as T
from mjx_model import build_mj_model

SCAN_FWD = (0.25, 0.6, 1.0, 1.5, 2.1)
SCAN_LAT = (-0.35, 0.0, 0.35)


class EnvState(NamedTuple):
    dx: mjx.Data
    key: jax.Array
    cmd: jax.Array            # (3,) vx, vy, wz
    prev_act: jax.Array       # (16,)
    prev_prev_act: jax.Array  # (16,)
    prev3_act: jax.Array      # (16,) 3-step delayed action (60 ms)
    hist: jax.Array           # (H, 60) noisy actor frames, oldest first
    step: jax.Array           # () steps in episode
    cmd_steps: jax.Array      # () steps since command was sampled
    friction: jax.Array       # () base friction of this episode
    patch: jax.Array          # () patchiness depth 0..0.5
    mu_eff: jax.Array         # (4,) current friction under each wheel
    payload: jax.Array        # () kg
    com: jax.Array            # (3,) m
    lag: jax.Array            # () 0, 1, 2, or 3
    crr: jax.Array            # () rolling resistance coefficient
    tc: jax.Array             # () wheel contact solref time constant
    motor_k: jax.Array        # () effort / saturation scale
    kp_k: jax.Array           # ()
    kd_k: jax.Array           # ()
    v_supply: jax.Array       # () baseline episode supply voltage factor (0.70..1.02)
    r_int: jax.Array          # () internal battery resistance [Ohm] (0.04..0.10)
    push_countdown: jax.Array
    push_left: jax.Array
    push_force: jax.Array     # (3,)
    lvl: jax.Array            # () terrain level of this env
    typ: jax.Array            # () terrain type of this episode
    x0: jax.Array             # () world x of the tile start
    yc: jax.Array             # () world y of the tile centre line
    err_acc: jax.Array        # () sum of |vx error| over the episode
    prev_vx: jax.Array        # () previous step body forward velocity for RMA3 skate_thrust
    ref_yaw: jax.Array        # () reference heading for straight sprint heading_drift lock


def _torch(x: jax.Array) -> torch.Tensor:
    return torch.from_dlpack(x)


class MjxEnv:
    def __init__(self, num_envs: int, device: str = "cuda", seed: int = 0):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.mj_model = build_mj_model()
        self.mx = mjx.put_model(self.mj_model)
        self.level = 0.0

        m = self.mj_model
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        legs = ("FL", "FR", "RL", "RR")
        self.base_id = bid("base")
        self.wheel_body_ids = jp.array([bid(f"{l}_wheel") for l in legs])
        self.calf_body_ids = jp.array([bid(f"{l}_calf_link") for l in legs])
        self.wheel_geom_ids = jp.array([gid(f"{l}_wheel_collision") for l in legs])
        self.wheel_dofs = jp.array([6 + i for i in C.WHEEL_IDX])
        assert self.base_id == 1

        # heightfield lookup constants (from the compiled model, so they cannot drift)
        self.nrow, self.ncol = int(m.hfield_nrow[0]), int(m.hfield_ncol[0])
        self.hmax = float(m.hfield_size[0, 2])
        self.dxc = 2.0 * float(m.hfield_size[0, 0]) / (self.ncol - 1)
        self.dyc = 2.0 * float(m.hfield_size[0, 1]) / (self.nrow - 1)

        # friction patch noise (fixed, shared by all envs); cells of PATCH_CELL metres
        ex, ey = T.world_size()
        pr = np.random.default_rng(1234)
        self.patch_grid = jp.array(pr.random((int(ey / C.PATCH_CELL) + 2, int(ex / C.PATCH_CELL) + 2)), dtype=jp.float32)

        rng = m.jnt_range[1:17].copy()
        mid = 0.5 * (rng[:, 0] + rng[:, 1])
        half = 0.5 * (rng[:, 1] - rng[:, 0]) * C.SOFT_LIMIT_FACTOR
        self.soft_lo = jp.array(mid - half, dtype=jp.float32)
        self.soft_hi = jp.array(mid + half, dtype=jp.float32)

        d = mujoco.MjData(m)
        d.qpos[2] = C.SPAWN_HEIGHT
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[7:23] = C.DEFAULT_JOINT_POS
        mujoco.mj_forward(m, d)
        self.d0 = mjx.put_data(m, d)

        self._reset_all = jax.jit(jax.vmap(self._reset_first, in_axes=(None, 0, None)))
        self._step_all = jax.jit(jax.vmap(self._step_one, in_axes=(None, 0, 0, None)))
        self._key = jax.random.PRNGKey(seed)
        self.state: EnvState | None = None

    # ------------------------------------------------------------------ public
    def set_level(self, level: float) -> None:
        self.level = float(np.clip(level, 0.0, 1.0))

    def reset(self):
        self._key, sub = jax.random.split(self._key)
        keys = jax.random.split(sub, self.num_envs)
        self.state, obs, critic_obs, aux = self._reset_all(self.mx, keys, jp.float32(self.level))
        return _torch(obs), _torch(critic_obs), {k: _torch(v) for k, v in aux.items()}

    def step(self, actions: torch.Tensor):
        a = jax.dlpack.from_dlpack(actions.detach().float().contiguous())
        out = self._step_all(self.mx, self.state, a, jp.float32(self.level))
        self.state, obs, critic_obs, aux, rew, term, trunc, metrics = out
        return (
            _torch(obs), _torch(critic_obs), {k: _torch(v) for k, v in aux.items()},
            _torch(rew), _torch(term), _torch(trunc), {k: _torch(v) for k, v in metrics.items()},
        )

    def terrain_stats(self) -> dict:
        lvl = np.asarray(self.state.lvl)
        typ = np.asarray(self.state.typ)
        out = {"mean": float(lvl.mean())}
        for i, name in enumerate(T.TYPES):
            sel = typ == i
            out[name] = float(lvl[sel].mean()) if sel.any() else float("nan")
        return out

    # ------------------------------------------------------------ terrain utils
    def _height(self, mx, x, y):
        """Bilinear terrain height (m) at world (x, y); x, y may be arrays."""
        gx = jp.clip(x / self.dxc, 0.0, self.ncol - 1.001)
        gy = jp.clip(y / self.dyc, 0.0, self.nrow - 1.001)
        j0, i0 = jp.floor(gx).astype(jp.int32), jp.floor(gy).astype(jp.int32)
        fx, fy = gx - j0, gy - i0
        hd = mx.hfield_data
        at = lambda i, j: hd[i * self.ncol + j]
        h = (at(i0, j0) * (1 - fx) * (1 - fy) + at(i0, j0 + 1) * fx * (1 - fy)
             + at(i0 + 1, j0) * (1 - fx) * fy + at(i0 + 1, j0 + 1) * fx * fy)
        return h * self.hmax

    def _patch_noise(self, x, y):
        gx = jp.clip(x / C.PATCH_CELL, 0.0, self.patch_grid.shape[1] - 1.001)
        gy = jp.clip(y / C.PATCH_CELL, 0.0, self.patch_grid.shape[0] - 1.001)
        j0, i0 = jp.floor(gx).astype(jp.int32), jp.floor(gy).astype(jp.int32)
        fx, fy = gx - j0, gy - i0
        g = self.patch_grid
        return (g[i0, j0] * (1 - fx) * (1 - fy) + g[i0, j0 + 1] * fx * (1 - fy)
                + g[i0 + 1, j0] * (1 - fx) * fy + g[i0 + 1, j0 + 1] * fx * fy)

    def _mu_under(self, s_friction, s_patch, x, y):
        return jp.clip(s_friction * (1.0 - s_patch * self._patch_noise(x, y)), 0.05, 2.0)

    def _terrain_feats(self, mx, dx):
        """wheel_ground (4,), knee_ground (4,), scan relative to wheel mean (15,)."""
        wxy = dx.xpos[self.wheel_body_ids, 0:2]
        kxy = dx.xpos[self.calf_body_ids, 0:2]
        wground = self._height(mx, wxy[:, 0], wxy[:, 1])
        kground = self._height(mx, kxy[:, 0], kxy[:, 1])
        qw, qx, qy, qz = dx.qpos[3], dx.qpos[4], dx.qpos[5], dx.qpos[6]
        yaw = jp.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        fwd, lat = jp.meshgrid(jp.array(SCAN_FWD), jp.array(SCAN_LAT), indexing="ij")
        px = dx.qpos[0] + jp.cos(yaw) * fwd - jp.sin(yaw) * lat
        py = dx.qpos[1] + jp.sin(yaw) * fwd + jp.cos(yaw) * lat
        scan = self._height(mx, px.reshape(-1), py.reshape(-1)) - jp.mean(wground)
        return wground, kground, scan

    def _model_for(self, mx, s):
        gf = mx.geom_friction.at[self.wheel_geom_ids, 0].set(s.mu_eff)
        sr = mx.geom_solref.at[self.wheel_geom_ids, 0].set(s.tc)
        bm = mx.body_mass.at[self.base_id].add(s.payload)
        bi = mx.body_ipos.at[self.base_id].add(s.com)
        return mx.replace(geom_friction=gf, geom_solref=sr, body_mass=bm, body_ipos=bi)

    # --------------------------------------------------------------- sampling
    @staticmethod
    def _vx_max(level):
        return C.VX_MAX_START + (C.VX_MAX_END - C.VX_MAX_START) * level

    def _sample_cmd(self, key, level):
        k = jax.random.split(key, 8)
        vmax = self._vx_max(level)
        vx_std = jax.random.uniform(k[0], minval=C.VX_MIN, maxval=vmax)
        sprint_lo = jp.minimum(2.8, vmax - 0.1)
        vx_sprint = jax.random.uniform(k[6], minval=sprint_lo, maxval=vmax)
        is_sprint = jax.random.uniform(k[7]) < C.SPRINT_CMD_PROB
        vx = jp.where(is_sprint, vx_sprint, vx_std)
        vy = jax.random.uniform(k[1], minval=-C.VY_RANGE, maxval=C.VY_RANGE)
        wz = jax.random.uniform(k[2], minval=-C.WZ_RANGE, maxval=C.WZ_RANGE)
        vy = jp.where(is_sprint | (jax.random.uniform(k[3]) < C.LAT_ZERO_PROB), 0.0, vy)
        wz = jp.where(is_sprint | (jax.random.uniform(k[4]) < C.YAW_ZERO_PROB), 0.0, wz)
        zero = (~is_sprint) & (jax.random.uniform(k[5]) < C.ZERO_CMD_PROB)
        return jp.where(zero, jp.zeros(3), jp.array([vx, vy, wz]))

    def _sample_dr(self, key):
        k = jax.random.split(key, 16)
        u = lambda kk, lo, hi: jax.random.uniform(kk, minval=lo, maxval=hi)
        friction = u(k[0], *C.FRICTION_RANGE)
        patch = u(k[1], *C.PATCH_DEPTH_RANGE)
        nominal = jax.random.uniform(k[2]) < C.NOMINAL_ENV_PROB
        payload = jp.where(nominal, 0.0, u(k[3], *C.PAYLOAD_RANGE))
        com_xy = jax.random.uniform(k[4], (2,), minval=-C.COM_XY_RANGE, maxval=C.COM_XY_RANGE)
        com_z = u(k[5], *C.COM_Z_RANGE)
        com = jp.where(nominal, jp.zeros(3), jp.concatenate([com_xy, com_z[None]]))
        lag = jax.random.choice(k[6], jp.array([0, 1, 2, 3]), p=jp.array(C.LAG_PROBS))
        countdown = jax.random.randint(k[7], (), C.PUSH_INTERVAL_STEPS[0], C.PUSH_INTERVAL_STEPS[1])
        crr = jp.where(jax.random.uniform(k[8]) < C.CRR_ZERO_PROB, 0.0, u(k[9], *C.CRR_RANGE))
        tc = u(k[10], *C.SOLREF_RANGE)
        motor_k = u(k[11], *C.MOTOR_STRENGTH_RANGE)
        kp_k = u(k[12], *C.GAIN_SCALE_RANGE)
        kd_k = u(k[13], *C.GAIN_SCALE_RANGE)
        v_supply = jp.where(nominal, 1.0, u(k[14], *C.SUPPLY_VOLTAGE_RANGE))
        r_int = jp.where(nominal, 0.05, u(k[15], *C.R_INT_RANGE))
        return friction, patch, payload, com, lag, countdown, crr, tc, motor_k, kp_k, kd_k, v_supply, r_int

    # ------------------------------------------------------------- observation
    def _frame(self, dx, cmd, prev_act, key, noisy: bool):
        gyro = dx.sensordata[0:3]
        qw, qx, qy, qz = dx.qpos[3], dx.qpos[4], dx.qpos[5], dx.qpos[6]
        grav = -jp.array([2.0 * (qx * qz - qw * qy),
                          2.0 * (qy * qz + qw * qx),
                          1.0 - 2.0 * (qx * qx + qy * qy)])
        qrel = dx.qpos[7:23] - jp.array(C.DEFAULT_JOINT_POS)
        dq = dx.qvel[6:22]
        if noisy:
            k = jax.random.split(key, 4)
            u = lambda kk, n, a: jax.random.uniform(kk, (n,), minval=-a, maxval=a)
            gyro = gyro + u(k[0], 3, C.NOISE_ANG_VEL)
            grav = grav + u(k[1], 3, C.NOISE_GRAVITY)
            qrel = qrel + u(k[2], 16, C.NOISE_JOINT_POS)
            dq = dq + u(k[3], 16, C.NOISE_JOINT_VEL)
        qrel = qrel * jp.array(C.LEG_MASK)
        return jp.concatenate([
            cmd, gyro * C.ANG_VEL_SCALE, grav, qrel, dq * C.JOINT_VEL_SCALE,
            prev_act, jp.array(C.POSE_CMD),
        ])

    def _slip(self, dx):
        vx = dx.sensordata[3]
        rim = dx.qvel[6:22][jp.array(C.WHEEL_IDX)] * C.WHEEL_RADIUS
        return jp.clip(jp.abs(rim - vx) / jp.maximum(jp.abs(vx), 1.0), 0.0, 1.0)

    def _priv_aux(self, s: EnvState, wheel_z, wground, scan):
        lin_vel = s.dx.sensordata[3:6]
        contact = (wheel_z - wground < C.WHEEL_RADIUS + 0.02).astype(jp.float32)
        mu = jp.mean(s.mu_eff)
        fr_n = (mu - 0.65) / 0.35
        push = jp.where(s.push_left > 0, s.push_force[:2], jp.zeros(2)) / 250.0
        wterr = (wground - jp.mean(wground)) * 10.0
        priv = jp.concatenate([
            lin_vel, contact, fr_n[None], (s.patch / 0.5)[None], (s.payload / 10.0)[None],
            s.com / jp.array([C.COM_XY_RANGE, C.COM_XY_RANGE, C.COM_Z_RANGE[1]]),
            push, s.lag.astype(jp.float32)[None], (s.crr / C.CRR_RANGE[1])[None],
            ((s.tc - 0.025) / 0.015)[None], (((s.motor_k * s.v_supply) - 0.85) / 0.15)[None],
            wterr, scan * 10.0,
        ])
        aux = {
            "vel": lin_vel,
            "slip": self._slip(s.dx),
            "contact": contact,
            "env": jp.array([fr_n, s.payload / 10.0, s.com[2] / C.COM_Z_RANGE[1],
                             s.crr / C.CRR_RANGE[1], (s.tc - 0.025) / 0.015]),
            "terrain": wterr,
        }
        return priv, aux

    def _observe(self, s, key, wheel_z, wground, scan):
        clean = self._frame(s.dx, s.cmd, s.prev_act, key, noisy=False)
        priv, aux = self._priv_aux(s, wheel_z, wground, scan)
        return s.hist.reshape(-1), jp.concatenate([clean, priv]), aux

    # ------------------------------------------------------------------- reset
    def _reset_first(self, mx, key, level):
        """Initial reset: random terrain level in TERRAIN_MIN_LEVEL..LEVELS, random episode phase."""
        k1, k2 = jax.random.split(key)
        lvl = jax.random.randint(k1, (), C.TERRAIN_MIN_LEVEL, T.LEVELS)
        s, obs, cobs, aux = self._reset_one(mx, k2, level, lvl, True)
        return s, obs, cobs, aux

    def _reset_one(self, mx, key, level, lvl, randomize_step):
        k = jax.random.split(key, 9)
        (friction, patch, payload, com, lag, countdown, crr, tc, motor_k, kp_k, kd_k, v_supply, r_int) = self._sample_dr(k[0])
        lvl = jp.where(jax.random.uniform(k[8]) < C.FLAT_ENV_PROB, jax.random.randint(k[8], (), 0, 3), lvl)
        typ = jax.random.choice(k[1], T.NTYPES, p=jp.array([0.08, 0.50, 0.05, 0.27, 0.10]))
        x0 = typ.astype(jp.float32) * T.TILE_X
        yc = lvl.astype(jp.float32) * T.TILE_Y + T.TILE_Y / 2
        # spawn on the start pad: x0 + 1.0 m, y within +-1 m, small heading offset
        px = x0 + 1.0
        py = yc + jax.random.uniform(k[2], minval=-1.0, maxval=1.0)
        yaw = jax.random.uniform(k[3], minval=-0.15, maxval=0.15)
        quat = jp.array([jp.cos(yaw / 2), 0.0, 0.0, jp.sin(yaw / 2)])
        noise = jax.random.uniform(k[4], (16,), minval=-0.02, maxval=0.02) * jp.array(C.LEG_MASK)
        qpos = self.d0.qpos.at[0:3].set(jp.array([px, py, C.SPAWN_HEIGHT])).at[3:7].set(quat)
        qpos = qpos.at[7:23].set(jp.array(C.DEFAULT_JOINT_POS) + noise)
        # d0 was forwarded at the nominal pose; skipping mjx.forward here is 3x faster and the
        # next mjx.step recomputes everything from qpos/qvel. The start pad is flat (height 0).
        dx = self.d0.replace(qpos=qpos, qvel=jp.zeros_like(self.d0.qvel))
        cmd = self._sample_cmd(k[5], level)
        cmd = cmd.at[0].set(jp.where(typ == 1, jp.clip(cmd[0], 0.3, 1.6), cmd[0]))  # stairs are slow
        zeros16 = jp.zeros(16)
        start = jp.where(randomize_step, jax.random.randint(k[6], (), 0, C.EPISODE_STEPS), 0)
        mu0 = self._mu_under(friction, patch, px, py) * jp.ones(4)
        frame = self._frame(dx, cmd, zeros16, k[7], noisy=True)
        s = EnvState(
            dx=dx, key=k[7], cmd=cmd, prev_act=zeros16, prev_prev_act=zeros16, prev3_act=zeros16,
            hist=jp.tile(frame[None, :], (C.HISTORY_LEN, 1)),
            step=start.astype(jp.int32), cmd_steps=jp.int32(0),
            friction=friction, patch=patch, mu_eff=mu0, payload=payload, com=com, lag=lag,
            crr=crr, tc=tc, motor_k=motor_k, kp_k=kp_k, kd_k=kd_k,
            push_countdown=countdown, push_left=jp.int32(0), push_force=jp.zeros(3),
            lvl=lvl.astype(jp.int32), typ=typ.astype(jp.int32), x0=x0, yc=yc, err_acc=jp.float32(0.0),
            v_supply=v_supply, r_int=r_int, prev_vx=jp.float32(0.0), ref_yaw=yaw,
        )
        wheel_z = self.d0.xpos[self.wheel_body_ids, 2]           # pad is flat: ground = 0
        obs, critic_obs, aux = self._observe(s, k[7], wheel_z, jp.zeros(4), jp.zeros(len(SCAN_FWD) * len(SCAN_LAT)))
        return s, obs, critic_obs, aux

    # -------------------------------------------------------------------- step
    def _step_one(self, mx, s: EnvState, action, level):
        key, k_reset, k_cmd, k_noise, k_push, k_next = jax.random.split(s.key, 6)
        mm = self._model_for(mx, s)

        a = jp.clip(action, -C.RAW_ACTION_CLIP, C.RAW_ACTION_CLIP)
        act_stack = jp.stack([a, s.prev_act, s.prev_prev_act, s.prev3_act], axis=0)
        applied = act_stack[s.lag]
        scale = jp.array(C.ACTION_SCALE)
        pos_target = jp.array(C.DEFAULT_JOINT_POS) + scale * applied
        vel_target = jp.clip(scale * applied, -C.WHEEL_TARGET_CLIP, C.WHEEL_TARGET_CLIP) * jp.array(C.WHEEL_MASK)
        kp, kd = jp.array(C.KP) * s.kp_k, jp.array(C.KD) * s.kd_k
        sat_base = jp.array(C.SATURATION_EFFORT) * s.motor_k
        eff_base = jp.array(C.EFFORT_LIMIT) * s.motor_k
        vnl_base = jp.array(C.VELOCITY_LIMIT)
        kt = jp.array(C.MOTOR_KT)
        leg_mask = jp.array(C.LEG_MASK)

        push_on = s.push_left > 0
        xfrc = jp.zeros_like(s.dx.xfrc_applied)
        xfrc = xfrc.at[self.base_id, 0:3].set(jp.where(push_on, s.push_force, jp.zeros(3)))

        # per-wheel friction under each wheel for this step (positions from the previous step)
        wxy0 = s.dx.xpos[self.wheel_body_ids, 0:2]
        wground0 = self._height(mx, wxy0[:, 0], wxy0[:, 1])
        in_contact = (s.dx.xpos[self.wheel_body_ids, 2] - wground0 < C.WHEEL_RADIUS + 0.02).astype(jp.float32)
        mass_total = 22.914 + s.payload
        normal = mass_total * 9.81 / 4.0 * in_contact

        # Wheel positions in base frame BEFORE substeps (for exact SkateSweep velocity)
        qw0, qx0, qy0, qz0 = s.dx.qpos[3], s.dx.qpos[4], s.dx.qpos[5], s.dx.qpos[6]
        yaw0 = jp.arctan2(2 * (qw0 * qz0 + qx0 * qy0), 1 - 2 * (qy0 * qy0 + qz0 * qz0))
        rel0 = s.dx.xpos[self.wheel_body_ids, 0:2] - s.dx.xpos[self.base_id, 0:2]
        wx_rel0 = jp.cos(yaw0) * rel0[:, 0] + jp.sin(yaw0) * rel0[:, 1]

        def substep(_, carry):
            dx, tau_prev, i_bus_acc, sat_pen_acc = carry
            sat = sat_base * s.v_supply
            eff = eff_base * s.v_supply
            vnl = vnl_base

            q, dq = dx.qpos[7:23], dx.qvel[6:22]
            tau = kp * (pos_target - q) * leg_mask + kd * (vel_target - dq)
            v_c = jp.clip(dq, -vnl * (1.0 + eff / sat), vnl * (1.0 + eff / sat))
            hi = jp.minimum(sat * (1.0 - v_c / vnl), eff)
            lo = jp.maximum(sat * (-1.0 - v_c / vnl), -eff)
            tau = jp.clip(tau, lo, hi)
            # Soft saturation ratio relative to directional available torque (matching envsuite metrics_v12.py)
            avail = jp.where(tau >= 0.0, jp.maximum(hi, 1e-3), jp.maximum(-lo, 1e-3))
            sat_ratio = jp.abs(tau) / avail
            sat_pen = jp.sum(jp.square(jp.maximum(0.0, sat_ratio - 0.72)))
            i_bus = jp.sum(jp.abs(tau) / kt)
            rr = -s.crr * C.WHEEL_RADIUS * normal * jp.tanh(dq[jp.array(C.WHEEL_IDX)])
            qfrc = jp.zeros_like(dx.qfrc_applied).at[self.wheel_dofs].set(rr)
            dx = mjx.step(mm, dx.replace(ctrl=tau, xfrc_applied=xfrc, qfrc_applied=qfrc))
            return dx, tau, i_bus_acc + i_bus / C.DECIMATION, sat_pen_acc + sat_pen / C.DECIMATION

        dx, tau, i_bus_mean, sat_pen_mean = jax.lax.fori_loop(
            0, C.DECIMATION, substep, (s.dx, jp.zeros(16), jp.float32(0.0), jp.float32(0.0))
        )

        wground, kground, scan = self._terrain_feats(mx, dx)
        wheel_z = dx.xpos[self.wheel_body_ids, 2]
        base_ref = jp.mean(wground)
        h_rel = dx.qpos[2] - base_ref

        # ---------------- reward ----------------
        cmd = s.cmd
        gyro = dx.sensordata[0:3]
        vel = dx.sensordata[3:6]
        qw, qx, qy, qz = dx.qpos[3], dx.qpos[4], dx.qpos[5], dx.qpos[6]
        g_x = -2.0 * (qx * qz - qw * qy)
        g_y = -2.0 * (qy * qz + qw * qx)
        upright = 1.0 - 2.0 * (qx * qx + qy * qy)
        q = dx.qpos[7:23]
        dq = dx.qvel[6:22]

        v_ref = jp.where(g_x < -0.20, jp.minimum(cmd[0], 1.8), cmd[0])  # climb at a speed the motor can hold
        e_vx = vel[0] - v_ref
        std_vx = jp.maximum(0.25, 0.2 * jp.abs(v_ref))
        r = {}
        r["track_vx"] = jp.maximum(0.0, 1.0 - jp.abs(e_vx) / 4.0) + 2.0 * jp.exp(-jp.square(e_vx) / jp.square(std_vx))
        r["track_vy"] = jp.exp(-jp.square(vel[1] - cmd[1]) / 0.0625)

        # Precision zero-yaw tracking & penalty
        w_zero = (jp.abs(cmd[2]) < 0.05).astype(jp.float32)
        straight = ((jp.abs(cmd[2]) < 0.05) & (jp.abs(cmd[1]) < 0.05)).astype(jp.float32)
        std_wz = jp.where(w_zero > 0.5, 0.05, 0.50)
        r["track_wz"] = jp.exp(-jp.square(gyro[2] - cmd[2]) / jp.square(std_wz))
        r["yaw_rate_zero"] = w_zero * jp.square(gyro[2])

        # Wheel positions in base frame AFTER substeps -> backward sweep velocity v_sweep (4,)
        yaw1 = jp.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        rel1 = dx.xpos[self.wheel_body_ids, 0:2] - dx.xpos[self.base_id, 0:2]
        wx_rel1 = jp.cos(yaw1) * rel1[:, 0] + jp.sin(yaw1) * rel1[:, 1]
        v_sweep = -(wx_rel1 - wx_rel0) / C.POLICY_DT  # >0 when wheel sweeps backward relative to trunk

        # Overdrive gate: activates when cmd_vx exceeds 2.60 m/s (rolling ceiling is 3.01 m/s at 35 rad/s)
        overdrive_gate = jp.clip((cmd[0] - C.SKATE_VX_THRESHOLD) / 0.5, 0.0, 1.0)

        # Closed-loop heading & lateral lock for 100m dash (RMA4 heading_drift_penalty + lateral_velocity_penalty)
        drift_relax = 1.0 - 0.50 * overdrive_gate
        r["heading_drift"] = straight * drift_relax * jp.square(jp.sin(yaw1 - s.ref_yaw))
        r["lateral_drift"] = straight * drift_relax * (jp.square(vel[1]) + 0.25 * jp.square(jp.clip(dx.qpos[1] - s.yc, -1.5, 1.5)))

        # High-speed flight & dynamic push relaxation
        vz_scale = 1.0 - 0.65 * overdrive_gate
        r["lin_vel_z"] = vz_scale * jp.square(vel[2])
        r["ang_vel_xy"] = jp.square(gyro[0]) + jp.square(gyro[1])
        r["orientation"] = vz_scale * (jp.square(g_x) + jp.square(g_y))
        h_target = C.NOMINAL_HEIGHT - C.CROUCH_AT_TOP_SPEED * jp.minimum(1.0, jp.abs(cmd[0]) / C.VX_MAX_END)
        r["base_height"] = jp.exp(-jp.square(h_rel - h_target) / jp.where(overdrive_gate > 0.1, 0.025, 0.01))
        standing = (jp.linalg.norm(cmd) < 0.1).astype(jp.float32)
        r["stand_still"] = standing * jp.sum(jp.square((q - jp.array(C.DEFAULT_JOINT_POS)) * leg_mask))
        viol = jp.maximum(self.soft_lo - q, 0.0) + jp.maximum(q - self.soft_hi, 0.0)
        r["joint_limits"] = jp.sum(viol * leg_mask)
        r["action_rate"] = vz_scale * jp.sum(jp.square(a - s.prev_act))
        r["action_smooth"] = vz_scale * jp.sum(jp.square(a - 2.0 * s.prev_act + s.prev_prev_act))
        slip = self._slip(dx)
        r["wheel_slip"] = vz_scale * jp.where(vel[0] > 0.5, jp.sum(jp.square(slip)), 0.0)

        # Differential + front-rear wheel drive equalization when going straight (FL=3, FR=7, RL=11, RR=15)
        diff_target = (
            jp.square(vel_target[3] - vel_target[7])
            + jp.square(vel_target[11] - vel_target[15])
            + 0.5 * jp.square(vel_target[3] - vel_target[11])
            + 0.5 * jp.square(vel_target[7] - vel_target[15])
        )
        r["wheel_target_diff"] = straight * diff_target

        # Harmonic 2.6 Hz diagonal phase clock: FL(0), FR(pi), RL(pi), RR(0)
        phi = 2.0 * jp.pi * C.SKATE_FREQ_HZ * (s.step.astype(jp.float32) * C.POLICY_DT)
        diag_phase = phi + jp.array([0.0, jp.pi, jp.pi, 0.0])
        m_drive = jp.maximum(0.0, jp.sin(diag_phase))   # Stance push phase
        m_swing = jp.maximum(0.0, -jp.sin(diag_phase))  # Swing recovery phase

        contact_now = (wheel_z - wground < C.WHEEL_RADIUS + 0.02).astype(jp.float32)
        # Drive reward: backward leg sweep while wheel is grounded
        r_drive = jp.sum(m_drive * contact_now * jp.clip(v_sweep, 0.0, 1.8))
        # Recovery reward: forward leg return while wheel is unloaded
        r_recover = jp.sum(m_swing * (1.0 - contact_now) * jp.clip(-v_sweep, 0.0, 1.8))
        r["skate_sweep"] = overdrive_gate * (r_drive + 0.5 * r_recover)

        # RMA3 leg_sweep_reward: gravity-compensated forward body acceleration above rolling ceiling
        a_prop = jp.where(s.step > 1, (vel[0] - s.prev_vx) / C.POLICY_DT - 9.81 * g_x, 0.0)
        r["skate_thrust"] = overdrive_gate * jp.clip(upright, 0.0, 1.0) * (
            jp.clip(a_prop / 2.5, 0.0, 1.0) + 0.5 * jp.clip((vel[0] - 3.0) / 1.0, 0.0, 1.5)
        )

        # Diagonal foot clearance during recovery phase
        wheel_clear = jp.clip((wheel_z - wground) - C.WHEEL_RADIUS, 0.0, 0.08)
        r["skate_clearance"] = overdrive_gate * jp.sum(
            m_swing * jp.exp(-jp.square(wheel_clear - C.SKATE_CLEARANCE_TARGET) / 0.0004)
        )

        # Kinematic front-rear wheel collision barrier in MJX (prevents FL-RL / FR-RR clashes in CPU MuJoCo)
        d_fl_rl = jp.linalg.norm(dx.xpos[self.wheel_body_ids[0]] - dx.xpos[self.wheel_body_ids[2]])
        d_fr_rr = jp.linalg.norm(dx.xpos[self.wheel_body_ids[1]] - dx.xpos[self.wheel_body_ids[3]])
        min_cross_dist = jp.minimum(d_fl_rl, d_fr_rr)
        r["cross_leg_clearance"] = jp.square(jp.maximum(0.22 - min_cross_dist, 0.0)) / 0.01

        # Relax leg torque and energy penalties during active overdrive skating
        effort_relax = 1.0 - 0.65 * overdrive_gate
        r["leg_torques"] = effort_relax * jp.sum(jp.square(tau * leg_mask))
        r["energy"] = effort_relax * jp.sum(jp.abs(tau * dq))
        r["torque_sat"] = sat_pen_mean

        cat_discount = jp.ones_like(upright)

        reward = sum(C.REWARD_WEIGHTS[n] * r[n] for n in C.REWARD_WEIGHTS) * C.POLICY_DT

        # ---------------- termination / truncation ----------------
        knee_z = dx.xpos[self.calf_body_ids, 2] - kground
        finite = jp.all(jp.isfinite(dx.qpos)) & jp.all(jp.isfinite(dx.qvel))
        terminated = (
            (upright < C.MAX_TILT_COS) | (h_rel < C.MIN_BASE_Z) | (h_rel > C.MAX_BASE_Z)
            | jp.any(knee_z < C.MIN_KNEE_Z) | (~finite)
        )
        reward = jp.where(terminated, reward + C.TERMINATION_PENALTY, reward)
        reward = jp.nan_to_num(reward, nan=C.TERMINATION_PENALTY, posinf=0.0, neginf=C.TERMINATION_PENALTY)
        new_step = s.step + 1
        dist = dx.qpos[0] - s.x0
        out_of_tile = (dist > T.TILE_X - 4.0) | (dist < -1.9) | (jp.abs(dx.qpos[1] - s.yc) > T.TILE_Y / 2 - 0.7)
        timeout = new_step >= C.EPISODE_STEPS
        truncated = (timeout | out_of_tile) & (~terminated)
        done = terminated | truncated

        # ---------------- terrain curriculum (per env) ----------------
        err_acc = s.err_acc + jp.abs(e_vx)
        mean_err = err_acc / jp.maximum(new_step, 1)
        good = mean_err < C.TERRAIN_GOOD_ERR
        earned = timeout | (dist > C.TERRAIN_PROMOTE_DIST)
        promote = truncated & good & earned
        demote = terminated
        lvl_next = jp.clip(s.lvl + promote.astype(jp.int32) - demote.astype(jp.int32), C.TERRAIN_MIN_LEVEL, T.LEVELS - 1)

        # ---------------- metrics for the speed curriculum ----------------
        top_band = ((new_step - 1 >= 0) & (s.cmd_steps >= C.CMD_SETTLE_STEPS) & (cmd[0] > 0.5)
                    & (cmd[0] >= 0.7 * self._vx_max(level)) & (s.lvl <= C.TERRAIN_SPEED_GATE_LEVEL))
        metrics = {"abs_err_vx": jp.abs(e_vx), "top_band": top_band.astype(jp.float32),
                   "vx": vel[0], "cmd_vx": cmd[0], "lvl": s.lvl.astype(jp.float32),
                   "typ": s.typ.astype(jp.float32), "dist": dist, "promote": promote.astype(jp.float32),
                   "demote": demote.astype(jp.float32), "cat_discount": cat_discount,
                   "v_sweep": jp.mean(jp.abs(v_sweep)), "i_bus": i_bus_mean,
        }

        # ---------------- command resample ----------------
        new_cmd_steps = s.cmd_steps + 1
        resample = new_cmd_steps >= C.CMD_RESAMPLE_STEPS
        cmd_next = jp.where(resample, self._sample_cmd(k_cmd, level), cmd)
        cmd_next = cmd_next.at[0].set(jp.where(s.typ == 1, jp.clip(cmd_next[0], 0.3, 1.6), cmd_next[0]))
        cmd_steps_next = jp.where(resample, 0, new_cmd_steps)
        # Update reference heading if turning or when resampling a new command segment
        ref_yaw_next = jp.where(resample | (w_zero < 0.5), yaw1, s.ref_yaw)

        # ---------------- push schedule ----------------
        push_left = jp.maximum(s.push_left - 1, 0)
        countdown = s.push_countdown - 1
        start_push = countdown <= 0
        kp1, kp2, kp3, kp4 = jax.random.split(k_push, 4)
        fy = jax.random.uniform(kp1, minval=C.PUSH_FORCE_Y[0], maxval=C.PUSH_FORCE_Y[1])
        fy = jp.where(jax.random.uniform(kp2) < 0.5, -fy, fy)
        fx = jax.random.uniform(kp3, minval=-C.PUSH_FORCE_X, maxval=C.PUSH_FORCE_X)
        push_force = jp.where(start_push, jp.array([fx, fy, 0.0]), s.push_force)
        push_left = jp.where(start_push, C.PUSH_DURATION_STEPS, push_left)
        countdown = jp.where(
            start_push,
            jax.random.randint(kp4, (), C.PUSH_INTERVAL_STEPS[0], C.PUSH_INTERVAL_STEPS[1]),
            countdown,
        )

        # ---------------- next state (no reset) ----------------
        frame = self._frame(dx, cmd_next, a, k_noise, noisy=True)
        hist = jp.concatenate([s.hist[1:], frame[None, :]], axis=0)
        wxy = dx.xpos[self.wheel_body_ids, 0:2]
        mu_eff = self._mu_under(s.friction, s.patch, wxy[:, 0], wxy[:, 1])
        s_next = s._replace(
            dx=dx, key=k_next, cmd=cmd_next, prev_act=a, prev_prev_act=s.prev_act, prev3_act=s.prev_prev_act, hist=hist,
            step=new_step, cmd_steps=cmd_steps_next, mu_eff=mu_eff, push_countdown=countdown,
            push_left=push_left, push_force=push_force, err_acc=err_acc,
            prev_vx=vel[0], ref_yaw=ref_yaw_next,
        )
        s_reset, _, _, _ = self._reset_one(mx, k_reset, level, lvl_next, False)
        s_out = jax.tree_util.tree_map(lambda r_, n_: jp.where(done, r_, n_), s_reset, s_next)
        s_out = s_out._replace(key=k_next)

        # observation of the state the policy sees next
        wg_o = jp.where(done, jp.zeros(4), wground)
        scan_o = jp.where(done, jp.zeros_like(scan), scan)
        wz_o = jp.where(done, self.d0.xpos[self.wheel_body_ids, 2], wheel_z)
        obs, critic_obs, aux = self._observe(s_out, k_noise, wz_o, wg_o, scan_o)
        return s_out, obs, critic_obs, aux, reward, terminated, truncated, metrics
