"""Batched MJX environment for the wheeled quadruped on procedural terrain (sprint).

Changes against aux_ppo/env.py: motor curve and clip match the evaluator, rolling resistance covers the
evaluator value, straight dashes with reference state init, adaptive command scheduling, a stride clock that
the policy can read (it was unobservable before), and rewards measured at the hub instead of the trunk.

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
import gait as G
import terrain as T
from command_curriculum import sprint_command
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
    ref_xy: jax.Array         # (2,) start of the current straight path, re-latched during turns
    phi: jax.Array            # () stride phase, 0..1
    sprint: jax.Array         # () this episode is a straight dash
    prev_contact: jax.Array   # (4,) wheels on the ground last step
    sat_run: jax.Array        # (16,) policy steps in a row each joint has been above 80% of available torque
    cruise_cmd: jax.Array     # (3,) high command; recovery cycles return to it
    maneuver_kind: jax.Array  # -1 sustained, 0 stop, 1 downshift, 2/3 turn
    profile_step: jax.Array
    run_steps: jax.Array
    recovery_steps: jax.Array
    command_accel: jax.Array  # 0 abrupt; otherwise a visible command ramp
    drv: jax.Array            # () a lane-keeping driver steers this episode (turn commands at speed)


def _torch(x: jax.Array) -> torch.Tensor:
    return torch.from_dlpack(x)


class MjxEnv:
    def __init__(self, num_envs: int, device: str = "cuda", seed: int = 0):
        # device: "cuda" on Kaggle, "cpu" for the selftest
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

        self.g = dict(C.GAIT)
        self.psi = G.phase_offset(self.g)
        self.flat_type = T.TYPES.index("flat")
        self.curb_type = T.TYPES.index("curbs")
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

    def step(self, actions: torch.Tensor, phase_in: torch.Tensor | None = None):
        if phase_in is not None:
            # Reward/contact timing must refer to the phase that produced the
            # action, including estimated-phase rollouts. It must not use an
            # independent clock to grade a different oscillator.
            phase = jax.dlpack.from_dlpack(phase_in.detach().float().contiguous())
            phi = G.wrap01(jp, jp.arctan2(phase[:,0], phase[:,1]) / (2.0 * jp.pi))
            self.state = self.state._replace(phi=phi)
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
        bin_ = mx.body_inertia.at[self.base_id].add(s.payload * C.PAYLOAD_INERTIA)
        return mx.replace(geom_friction=gf, geom_solref=sr, body_mass=bm, body_ipos=bi, body_inertia=bin_)

    # --------------------------------------------------------------- sampling
    @staticmethod
    def _vx_max(level):
        return C.VX_MAX_START + (C.VX_MAX_END - C.VX_MAX_START) * level

    def _sample_cmd(self, key, level):
        """Returns (cmd, is_sprint). A dash is a constant full-stick command, like the 100 m run."""
        k = jax.random.split(key, 10)
        vmax = self._vx_max(level)
        is_sprint = jax.random.uniform(k[7]) < C.SPRINT_CMD_PROB
        vx_std = jax.random.uniform(k[0], minval=C.VX_MIN, maxval=jp.minimum(vmax, C.VX_GENERAL_MAX))
        vx_sprint = jp.where(jax.random.uniform(k[8]) < C.SPRINT_AT_FRONTIER_PROB, vmax,
                             jax.random.uniform(k[6], minval=jp.maximum(2.4, vmax - 1.5), maxval=vmax))
        vx = jp.where(is_sprint, vx_sprint, vx_std)
        vy = jax.random.uniform(k[1], minval=-C.VY_RANGE, maxval=C.VY_RANGE)
        wz = jax.random.uniform(k[2], minval=-C.WZ_RANGE, maxval=C.WZ_RANGE)
        vy = jp.where(is_sprint | (jax.random.uniform(k[3]) < C.LAT_ZERO_PROB), 0.0, vy)
        wz = jp.where(jax.random.uniform(k[4]) < C.YAW_ZERO_PROB, 0.0, wz)
        wz_sprint = jp.where(jax.random.uniform(k[9]) < C.SPRINT_YAW_PROB,
                             jax.random.uniform(k[2], minval=-C.SPRINT_YAW, maxval=C.SPRINT_YAW), 0.0)
        wz = jp.where(is_sprint, wz_sprint, wz)
        zero = (~is_sprint) & (jax.random.uniform(k[5]) < C.ZERO_CMD_PROB)
        return jp.where(zero, jp.zeros(3), jp.array([vx, vy, wz])), is_sprint

    def _sample_dr(self, key):
        k = jax.random.split(key, 16)
        u = lambda kk, lo, hi: jax.random.uniform(kk, minval=lo, maxval=hi)
        friction = u(k[0], *C.FRICTION_RANGE)
        patch = u(k[1], *C.PATCH_DEPTH_RANGE)
        nominal = jax.random.uniform(k[2]) < C.NOMINAL_ENV_PROB
        pay_u = jax.random.uniform(k[3])
        pay_full = pay_u < C.PAYLOAD_FULL_PROB
        pay_frac = (pay_u - C.PAYLOAD_FULL_PROB) / max(1e-6, 1.0 - C.PAYLOAD_FULL_PROB)  # reuses the same draw, still uniform
        pay = jp.where(pay_full, C.PAYLOAD_RANGE[1], C.PAYLOAD_RANGE[0] + (C.PAYLOAD_RANGE[1] - C.PAYLOAD_RANGE[0]) * pay_frac)
        payload = jp.where(nominal, 0.0, pay)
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

    @staticmethod
    def _rim(dx):
        """Mean wheel rim speed: the quantity the stride blend follows, the same one the policy reads from its observation."""
        return jp.mean(jp.maximum(dx.qvel[6:22][jp.array(C.WHEEL_IDX)], 0.0)) * C.WHEEL_RADIUS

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
        """Estimator target only: rim speed against trunk speed. The reward uses hub speed instead."""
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
        ph = jp.array([jp.sin(2.0 * jp.pi * s.phi), jp.cos(2.0 * jp.pi * s.phi)])
        al = G.alpha_of(jp, s.cmd[0], self._rim(s.dx) + 0.2, self.g)
        aux["phase"] = ph
        aux["alpha"] = al
        aux["phase_labeled"] = jp.float32(1.0)  # train.py masks out estimated-phase rollouts
        return s.hist.reshape(-1), jp.concatenate([clean, priv, ph, al[None]]), aux

    # ------------------------------------------------------------------- reset
    def _reset_first(self, mx, key, level):
        """Initial reset: random terrain level in TERRAIN_MIN_LEVEL..LEVELS, random episode phase."""
        k1, k2 = jax.random.split(key)
        lvl = jax.random.randint(k1, (), C.TERRAIN_MIN_LEVEL, T.LEVELS)
        s, obs, cobs, aux = self._reset_one(mx, k2, level, lvl, True)
        return s, obs, cobs, aux

    def _reset_one(self, mx, key, level, lvl, randomize_step):
        k = jax.random.split(key, 14)
        (friction, patch, payload, com, lag, countdown, crr, tc, motor_k, kp_k, kd_k, v_supply, r_int) = self._sample_dr(k[0])
        cmd, is_sprint = self._sample_cmd(k[5], level)
        lvl = jp.where(jax.random.uniform(k[8]) < C.FLAT_ENV_PROB, jax.random.randint(k[8], (), 0, 3), lvl)
        typ = jax.random.choice(k[1], T.NTYPES, p=jp.array(C.TYPE_PROBS))
        dash_u = jax.random.uniform(k[9])
        dash_flat = is_sprint & (dash_u < C.SPRINT_FLAT_PROB)
        dash_curb = is_sprint & (dash_u >= C.SPRINT_FLAT_PROB) & (dash_u < C.SPRINT_FLAT_PROB + C.SPRINT_CURB_PROB)
        typ = jp.where(dash_flat, self.flat_type, typ)
        lvl = jp.where(dash_flat, jax.random.randint(k[10], (), 0, 2), lvl)
        # every height, every time: flat dashes overwrite the per-env level, so a curriculum would not hold
        typ = jp.where(dash_curb, self.curb_type, typ)
        lvl = jp.where(dash_curb, jax.random.randint(k[10], (), 0, C.CURB_LEVEL_MAX + 1), lvl)
        # dashes over stairs and speed bumps at the dash command, every rise up to a cap, so obstacles are met at speed
        c0 = C.SPRINT_FLAT_PROB + C.SPRINT_CURB_PROB
        dash_steps = is_sprint & (dash_u >= c0) & (dash_u < c0 + C.SPRINT_STEPS_PROB)
        dash_bumps = is_sprint & (dash_u >= c0 + C.SPRINT_STEPS_PROB) & (dash_u < c0 + C.SPRINT_STEPS_PROB + C.SPRINT_BUMPS_PROB)
        k_lv = jax.random.split(k[10], 2)
        typ = jp.where(dash_steps, 1, typ)
        lvl = jp.where(dash_steps, jax.random.randint(k_lv[0], (), 0, C.SPRINT_STEPS_LEVEL_MAX + 1), lvl)
        typ = jp.where(dash_bumps, 2, typ)
        lvl = jp.where(dash_bumps, jax.random.randint(k_lv[1], (), 0, C.SPRINT_BUMPS_LEVEL_MAX + 1), lvl)
        c1 = c0 + C.SPRINT_STEPS_PROB + C.SPRINT_BUMPS_PROB
        dash_field = is_sprint & (dash_u >= c1) & (dash_u < c1 + C.SPRINT_FIELD_PROB)
        typ = jp.where(dash_field, T.TYPES.index("field"), typ)
        lvl = jp.where(dash_field, jax.random.randint(jax.random.fold_in(k[10], 7), (), 0, C.SPRINT_FIELD_LEVEL_MAX + 1), lvl)
        # MK7 (M6): dashes on any non-flat tile keep the command at or below SPRINT_TERRAIN_CMD_MAX; only flat dashes see the
        # raised frontier, so speed is learned where it is measured and robustness where it is needed.
        cmd = cmd.at[0].set(jp.where(is_sprint & (typ != self.flat_type), jp.minimum(cmd[0], C.SPRINT_TERRAIN_CMD_MAX), cmd[0]))
        x0 = typ.astype(jp.float32) * T.TILE_X
        yc = lvl.astype(jp.float32) * T.TILE_Y + T.TILE_Y / 2
        # spawn on the start pad: x0 + 1.0 m, y within +-1 m, small heading offset
        px = x0 + 1.0
        py = yc + jax.random.uniform(k[2], minval=-1.0, maxval=1.0)
        yaw = jp.where(dash_flat, 0.3, 1.0) * jax.random.uniform(k[3], minval=-0.15, maxval=0.15)
        quat = jp.array([jp.cos(yaw / 2), 0.0, 0.0, jp.sin(yaw / 2)])
        noise = jax.random.uniform(k[4], (16,), minval=-0.02, maxval=0.02) * jp.array(C.LEG_MASK)

        # Reference state init: part of the dashes start already fast, on the reference. Everything
        # interesting happens above the rolling limit; without this most samples are spent getting there.
        phi = jax.random.uniform(k[11])
        rsi = is_sprint & (jax.random.uniform(k[12]) < C.RSI_PROB)
        v_hi = jp.maximum(C.RSI_V_LO + 0.1, jp.minimum(cmd[0], self._vx_max(level)) - 0.1)
        v0 = jp.where(rsi, jax.random.uniform(k[13], minval=C.RSI_V_LO, maxval=v_hi), 0.0)
        al = G.alpha_of(jp, cmd[0], v0, self.g) * rsi.astype(jp.float32)
        t1, t2, _ = G.leg_targets(jp, phi, al, self.g)
        q_ref = jp.array(C.DEFAULT_JOINT_POS).at[jp.array([1, 5, 9, 13])].set(t1).at[jp.array([2, 6, 10, 14])].set(t2)
        q_ref = jp.where(al > 0.0, q_ref, jp.array(C.DEFAULT_JOINT_POS))
        _, _, u = G.stride_params(al, self.g)
        wheel0 = jp.clip((v0 - u) / C.WHEEL_RADIUS, 0.0, C.WHEEL_MAX_SPEED)
        h0 = jp.where(al > 0.0, C.WHEEL_RADIUS - (self.g["z0"] * al + (1.0 - al) * (C.WHEEL_RADIUS - C.SPAWN_HEIGHT)) + 0.004, C.SPAWN_HEIGHT)

        qpos = self.d0.qpos.at[0:3].set(jp.array([px, py, h0])).at[3:7].set(quat)
        qpos = qpos.at[7:23].set(q_ref + noise)
        qvel = jp.zeros_like(self.d0.qvel).at[0].set(jp.cos(yaw) * v0).at[1].set(jp.sin(yaw) * v0).at[self.wheel_dofs].set(wheel0)
        # d0 was forwarded at the nominal pose; skipping mjx.forward here is 3x faster and the
        # next mjx.step recomputes everything from qpos/qvel. The start pad is flat (height 0).
        dx = self.d0.replace(qpos=qpos, qvel=qvel, sensordata=self.d0.sensordata.at[3].set(v0))
        cmd = cmd.at[0].set(jp.where(typ == 1, jp.clip(cmd[0], 0.3, jp.where(is_sprint, C.SPRINT_STAIR_CMD_MAX, C.STAIR_COMMAND_MAX)), cmd[0]))
        zeros16 = jp.zeros(16)
        start = jp.where(randomize_step, jax.random.randint(k[6], (), 0, C.EPISODE_STEPS), 0)
        mu0 = self._mu_under(friction, patch, px, py) * jp.ones(4)
        ck = jax.random.split(jax.random.fold_in(k[5], 731), 6)
        maneuver = is_sprint & (jax.random.uniform(ck[0]) < C.SPRINT_TRANSITION_PROB)
        kind = jp.where(maneuver, jax.random.randint(ck[1], (), 0, 4), -1)
        cmd = cmd.at[1].set(jp.where(maneuver, 0.0, cmd[1])).at[2].set(jp.where(maneuver, 0.0, cmd[2]))
        frame = self._frame(dx, cmd, zeros16, k[7], noisy=True)
        run_steps = jax.random.randint(ck[2], (), *C.SPRINT_RUN_STEPS)
        recovery_steps = jax.random.randint(ck[3], (), *C.SPRINT_RECOVERY_STEPS)
        command_accel = jp.where(jax.random.uniform(ck[4]) < C.SPRINT_ABRUPT_PROB, 0.0,
                                 jax.random.uniform(ck[5], minval=C.SPRINT_COMMAND_ACCEL[0], maxval=C.SPRINT_COMMAND_ACCEL[1]))
        drv = is_sprint & (jax.random.uniform(jax.random.fold_in(k[5], 977)) < C.SPRINT_DRIVER_PROB) & ~(maneuver & (kind >= 2))
        s = EnvState(
            dx=dx, key=k[7], cmd=cmd, prev_act=zeros16, prev_prev_act=zeros16, prev3_act=zeros16,
            hist=jp.tile(frame[None, :], (C.HISTORY_LEN, 1)),
            step=start.astype(jp.int32), cmd_steps=jp.int32(0),
            friction=friction, patch=patch, mu_eff=mu0, payload=payload, com=com, lag=lag,
            crr=crr, tc=tc, motor_k=motor_k, kp_k=kp_k, kd_k=kd_k,
            push_countdown=countdown, push_left=jp.int32(0), push_force=jp.zeros(3),
            lvl=lvl.astype(jp.int32), typ=typ.astype(jp.int32), x0=x0, yc=yc, err_acc=jp.float32(0.0), ref_xy=jp.array([px, py]),
            v_supply=v_supply, r_int=r_int, prev_vx=v0, ref_yaw=yaw,
            phi=phi, sprint=is_sprint, prev_contact=jp.ones(4), sat_run=jp.zeros(16),
            cruise_cmd=cmd, maneuver_kind=kind, profile_step=jp.int32(0),
            run_steps=run_steps, recovery_steps=recovery_steps, command_accel=command_accel, drv=drv,
        )
        wheel_z = self.d0.xpos[self.wheel_body_ids, 2]           # pad is flat: ground = 0
        obs, critic_obs, aux = self._observe(s, k[7], wheel_z, jp.zeros(4), jp.zeros(len(SCAN_FWD) * len(SCAN_LAT)))
        return s, obs, critic_obs, aux

    def _phase_from_legs(self, q, v_sweep, f_now):
        """Stride phase read from the hubs: s = (xFL + xRR) - (xFR + xRL), see gait.phase_offset."""
        x, _ = G.fk(jp, q[jp.array([1, 5, 9, 13])], q[jp.array([2, 6, 10, 14])])
        s_ = (x[0] + x[3]) - (x[1] + x[2])
        ds = -((v_sweep[0] + v_sweep[3]) - (v_sweep[1] + v_sweep[2]))
        return jp.arctan2(-ds / (2.0 * jp.pi * f_now), s_) / (2.0 * jp.pi) + self.psi

    # -------------------------------------------------------------------- step
    @staticmethod
    def _limit_action(action, dq):
        """Same policy-time wheel bounds as export; history records this output.

        The raw Gaussian sample stays in PPO storage. Actuator lag is applied
        AFTER these policy-time limits, just as a delayed deployed action is.
        """
        a = jp.clip(action, -C.RAW_ACTION_CLIP, C.RAW_ACTION_CLIP)
        scale = jp.array(C.ACTION_SCALE)
        w = jp.maximum(dq, 0.0)
        avail = jp.maximum(14.0 * (1.0 - w / 45.0), 0.5)
        vmax = jp.minimum(w + C.WHEEL_SAT_LIMIT * avail / 0.5, C.WHEEL_TARGET_CLIP)
        target = jp.minimum(a * scale, vmax)
        if C.WHEEL_BRAKE_LIMIT < 1.0:
            brake_avail = jp.clip(14.0 * (1.0 + dq / 45.0), 0.0, 14.0)
            vmin = jp.clip(dq - C.WHEEL_BRAKE_LIMIT * brake_avail / 0.5, -C.WHEEL_TARGET_CLIP, C.WHEEL_TARGET_CLIP)
            target = jp.maximum(target, vmin)
        return jp.where(jp.array(C.WHEEL_MASK) > 0.5, target / scale, a)

    def _step_one(self, mx, s: EnvState, action, level):
        key, k_reset, k_cmd, k_noise, k_push, k_next = jax.random.split(s.key, 6)
        mm = self._model_for(mx, s)

        a = self._limit_action(action, s.dx.qvel[6:22])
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
            dx, tau_prev, i_bus_acc, sat_pen_acc, sat80, _ = carry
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
            sat_pen = jp.sum(jp.square(jp.maximum(0.0, sat_ratio - C.LEG_SAT_LEVEL)) * leg_mask)
            sat80_now = jp.array([jp.any((sat_ratio > 0.8) & (leg_mask > 0.5)), jp.any((sat_ratio > 0.8) & (leg_mask < 0.5))]).astype(jp.float32)
            i_bus = jp.sum(jp.abs(tau) / kt)
            rr = -s.crr * C.WHEEL_RADIUS * normal * jp.tanh(dq[jp.array(C.WHEEL_IDX)])
            qfrc = jp.zeros_like(dx.qfrc_applied).at[self.wheel_dofs].set(rr)
            dx = mjx.step(mm, dx.replace(ctrl=tau, xfrc_applied=xfrc, qfrc_applied=qfrc))
            return dx, tau, i_bus_acc + i_bus / C.DECIMATION, sat_pen_acc + sat_pen / C.DECIMATION, sat80 + sat80_now / C.DECIMATION, sat_ratio

        dx, tau, i_bus_mean, sat_pen_mean, sat80_mean, ratio_last = jax.lax.fori_loop(
            0, C.DECIMATION, substep, (s.dx, jp.zeros(16), jp.float32(0.0), jp.float32(0.0), jp.zeros(2), jp.zeros(16))
        )
        # The suite's torque gate: no joint above 80% of available torque for more than 5 samples at 50 Hz
        sat_run = (s.sat_run + 1.0) * (ratio_last > 0.8)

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

        alpha = G.alpha_of(jp, cmd[0], self._rim(dx) + 0.2, self.g)
        v_goal = jp.where(g_x < -0.20, jp.minimum(cmd[0], 1.8), cmd[0])  # climb at a speed the motor can hold
        # Adaptive command scheduling: the reference never runs away from the real speed, so a command far
        # beyond the robot still gives a usable gradient instead of a reason to give up.
        v_ref = jp.clip(v_goal, vel[0] - C.ACS_DV, vel[0] + C.ACS_DV)
        e_vx = vel[0] - v_ref
        std_vx = jp.maximum(0.25, 0.2 * jp.abs(v_ref))
        r = {}
        r["track_vx"] = jp.maximum(0.0, 1.0 - jp.abs(e_vx) / 4.0) + 2.0 * jp.exp(-jp.square(e_vx) / jp.square(std_vx))
        # plain pay for going fast, up to the command, in dash episodes (the record-run papers raise this weight with speed)
        r["speed"] = (s.sprint & (cmd[0] > 0.1)).astype(jp.float32) * jp.clip(vel[0], 0.0, jp.maximum(cmd[0], 0.1)) / 4.0
        r["track_vy"] = jp.exp(-jp.square(vel[1] - cmd[1]) / 0.0625)

        # Precision zero-yaw tracking & penalty
        w_zero = (jp.abs(cmd[2]) < 0.05).astype(jp.float32)
        straight = ((jp.abs(cmd[2]) < 0.05) & (jp.abs(cmd[1]) < 0.05)).astype(jp.float32)
        std_wz = jp.where(w_zero > 0.5, 0.05, C.TRACK_WZ_STD)
        r["track_wz"] = jp.exp(-jp.square(gyro[2] - cmd[2]) / jp.square(std_wz))
        r["yaw_rate_zero"] = w_zero * jp.square(gyro[2])

        # Wheel positions in base frame AFTER substeps -> backward sweep velocity v_sweep (4,)
        yaw1 = jp.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        rel1 = dx.xpos[self.wheel_body_ids, 0:2] - dx.xpos[self.base_id, 0:2]
        wx_rel1 = jp.cos(yaw1) * rel1[:, 0] + jp.sin(yaw1) * rel1[:, 1]
        v_sweep = -(wx_rel1 - wx_rel0) / C.POLICY_DT  # >0 when the hub sweeps backward under the trunk

        drift_relax = 1.0 - C.RELAX_DRIFT * alpha
        # MK7 (M2): heading/cross-track drift only matter while commanded forward OR still moving (braking from speed keeps its
        # heading); at a standstill they asked for an on-the-spot heading correction the robot cannot make (push recovery).
        fwd = ((cmd[0] > 0.2) | (jp.abs(vel[0]) > 0.5)).astype(jp.float32)
        r["heading_drift"] = fwd * straight * drift_relax * jp.square(jp.sin(yaw1 - s.ref_yaw))
        path_delta = dx.qpos[:2] - s.ref_xy
        cross_track = -jp.sin(s.ref_yaw) * path_delta[0] + jp.cos(s.ref_yaw) * path_delta[1]
        r["lateral_drift"] = fwd * straight * drift_relax * (jp.square(vel[1]) + 0.25 * jp.square(jp.clip(cross_track, -2.5, 2.5)))

        relax = 1.0 - C.RELAX_BODY * alpha       # a stride bounces and rocks; do not punish it for that
        r["lin_vel_z"] = relax * jp.square(vel[2])
        r["ang_vel_xy"] = jp.square(gyro[0]) + jp.square(gyro[1])
        r["orientation"] = relax * (jp.square(g_x) + jp.square(g_y))
        h_target = (C.NOMINAL_HEIGHT - C.CROUCH_AT_TOP_SPEED * jp.minimum(1.0, jp.abs(cmd[0]) / 3.0)) * (1.0 - alpha) + (C.WHEEL_RADIUS - self.g["z0"]) * alpha
        r["base_height"] = jp.exp(-jp.square(h_rel - h_target) / jp.where(alpha > 0.1, 0.025, 0.01))
        standing = (jp.linalg.norm(cmd) < 0.1).astype(jp.float32)
        r["stand_still"] = standing * jp.sum(jp.square((q - jp.array(C.DEFAULT_JOINT_POS)) * leg_mask))
        r["stop_motion"] = standing * (jp.sum(jp.square(vel[:2])) + 0.25 * jp.square(gyro[2]))
        pitch_s = 2.0 * (qw * qy - qz * qx)                       # sin(pitch)
        braking = (s.sprint & (cmd[0] < 0.5) & (jp.abs(vel[0]) > 0.5)).astype(jp.float32)
        r["brake_pitch"] = braking * (4.0 * jp.square(pitch_s) + 0.05 * jp.square(gyro[1]))
        r["driver_track"] = (s.drv & (cmd[0] > 0.1)).astype(jp.float32) * jp.exp(-jp.square(gyro[2] - cmd[2]) / 0.0625)
        viol = jp.maximum(self.soft_lo - q, 0.0) + jp.maximum(q - self.soft_hi, 0.0)
        r["joint_limits"] = jp.sum(viol * leg_mask)
        smooth = 1.0 - C.RELAX_SMOOTH * alpha       # the feed-forward is part of the action, so it moves fast on purpose
        r["action_rate"] = smooth * jp.sum(jp.square(a - s.prev_act))
        r["action_smooth"] = smooth * jp.sum(jp.square(a - 2.0 * s.prev_act + s.prev_prev_act))
        r["transition_smooth"] = 4.0 * alpha * (1.0 - alpha) * (jp.sum(jp.square(a - s.prev_act)) + jp.square(gyro[1]))

        # Differential + front-rear wheel drive equalization when going straight (FL=3, FR=7, RL=11, RR=15)
        diff_target = (
            jp.square(vel_target[3] - vel_target[7])
            + jp.square(vel_target[11] - vel_target[15])
            + (1.0 - alpha) * 0.5 * jp.square(vel_target[3] - vel_target[11])
            + (1.0 - alpha) * 0.5 * jp.square(vel_target[7] - vel_target[15])
        )
        # MK7 (M1): equal wheel targets matter only while ROLLING straight. In stride and while braking, the drive/brake limiter ties
        # every target to its own wheel's speed, so the term penalised wheel-speed differences the policy cannot change (measured:
        # 95-96 % of the braking reward, 15 % of cruise) and opposed the feed-forward yaw law. Was (1 - 0.8 alpha), ungated.
        r["wheel_target_diff"] = straight * (1.0 - braking) * (1.0 - alpha) * diff_target

        contact_now = (wheel_z - wground < C.WHEEL_RADIUS + 0.02).astype(jp.float32)
        rim = dq[jp.array(C.WHEEL_IDX)] * C.WHEEL_RADIUS
        hub_ground = vel[0] - v_sweep
        slip_v = hub_ground - rim
        r["stance_slip"] = jp.sum(contact_now * jp.square(slip_v))
        # Ground speed matching: the rim should meet the ground at the speed the hub arrives at (touchdown loss)
        touchdown = contact_now * (1.0 - s.prev_contact)
        r["touchdown"] = jp.sum(touchdown * jp.square(slip_v))
        # The stride itself, read at the hub: how fast grounded hubs slide back under the trunk
        r["stride_gear"] = alpha * jp.sum(contact_now * jp.clip(v_sweep, 0.0, 3.0)) / 4.0
        # Periodic reward composition: contact where the reference has stance, none where it has swing
        _, _, in_st = G.hub_path(jp, G.wrap01(jp, s.phi + jp.array([0.0, 0.5, 0.5 + self.g["delta"], self.g["delta"]])), 0.0, 0.0, 3.0, self.g["D"], 0.0)
        r["contact_sched"] = alpha * jp.mean(jp.where(in_st, contact_now, 1.0 - contact_now))

        # Same-side wheels must not meet (self-contact is scored; MJX does not simulate it)
        d_fl_rl = jp.linalg.norm(dx.xpos[self.wheel_body_ids[0]] - dx.xpos[self.wheel_body_ids[2]])
        d_fr_rr = jp.linalg.norm(dx.xpos[self.wheel_body_ids[1]] - dx.xpos[self.wheel_body_ids[3]])
        min_cross_dist = jp.minimum(d_fl_rl, d_fr_rr)
        r["cross_leg_clearance"] = jp.square(jp.maximum(C.CROSS_LEG_MIN - min_cross_dist, 0.0)) / 0.01

        effort_relax = 1.0 - 0.65 * alpha
        r["leg_torques"] = effort_relax * jp.sum(jp.square(tau * leg_mask))
        r["energy"] = effort_relax * jp.sum(jp.abs(tau * dq))
        r["torque_sat"] = sat_pen_mean
        r["abad_mirror"] = straight * (jp.square(q[0] + q[4]) + jp.square(q[8] + q[12]))      # hips mirrored left to right, only when going straight
        r["sat_run"] = jp.sum(jp.square(jp.clip(sat_run - C.SAT_RUN_FREE, 0.0, C.SAT_RUN_CAP)))   # bounded: unbounded it taught the robot to stand still

        reward = sum(C.REWARD_WEIGHTS[n] * r[n] for n in C.REWARD_WEIGHTS) * C.POLICY_DT

        # ---------------- termination / truncation ----------------
        knee_z = dx.xpos[self.calf_body_ids, 2] - kground
        finite = jp.all(jp.isfinite(dx.qpos)) & jp.all(jp.isfinite(dx.qvel))
        terminated = (
            (upright < C.MAX_TILT_COS) | (h_rel < C.MIN_BASE_Z) | (h_rel > C.MAX_BASE_Z)
            | jp.any(knee_z < C.MIN_KNEE_Z) | (~finite)
        )
        lane_exit = s.sprint & (straight > 0.5) & (jp.abs(cross_track) > C.SPRINT_LANE_HALF_WIDTH)
        if C.SPRINT_LANE_HALF_WIDTH > 0:
            terminated = terminated | lane_exit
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
        vmax_now = self._vx_max(level)
        top_band = s.sprint & (s.cmd_steps >= C.CMD_SETTLE_STEPS) & (cmd[0] >= vmax_now - 0.06) & (s.typ == self.flat_type)
        metrics = {"top_band": top_band.astype(jp.float32), "vx": vel[0], "cmd_vx": cmd[0], "lvl": s.lvl.astype(jp.float32),
                   "phase_used": s.phi,
                   "typ": s.typ.astype(jp.float32), "dist": dist, "promote": promote.astype(jp.float32),
                   "demote": demote.astype(jp.float32), "sprint": s.sprint.astype(jp.float32),
                   "alpha": alpha, "tgt": pos_target, "v_sweep": jp.mean(jp.clip(v_sweep, 0.0, 4.0) * contact_now),
                   "contact_frac": jp.mean(contact_now), "slip_v": jp.mean(contact_now * jp.abs(slip_v)),
                   "wheel_w": jp.mean(dq[jp.array(C.WHEEL_IDX)]), "h_rel": h_rel,
                   "sat_run_max": jp.max(sat_run) * C.POLICY_DT, "sat80_leg": sat80_mean[0], "sat80_wheel": sat80_mean[1], "cross_min": min_cross_dist,
                   "torque_violation": (jp.max(sat_run) > 5).astype(jp.float32), "cross_track": cross_track,
                   "stop_sample": (s.sprint & (jp.linalg.norm(cmd) < 0.1)).astype(jp.float32),
                   "stop_speed": jp.linalg.norm(vel[:2]), "lane_exit": lane_exit.astype(jp.float32) if C.SPRINT_LANE_HALF_WIDTH > 0 else jp.float32(0.0),
                   **{"r_" + n: C.REWARD_WEIGHTS[n] * r[n] for n in C.REWARD_WEIGHTS},
        }

        # ---------------- command resample ----------------
        new_cmd_steps = s.cmd_steps + 1
        resample = new_cmd_steps >= C.CMD_RESAMPLE_STEPS
        new_cmd, _ = self._sample_cmd(k_cmd, level)
        cmd_next = jp.where(resample & (~s.sprint), new_cmd, cmd)   # a dash keeps its stick position
        profile_step_next = s.profile_step + 1
        if C.SPRINT_TRANSITION_PROB > 0:
            scheduled = sprint_command(s.cruise_cmd, profile_step_next, s.run_steps, s.recovery_steps,
                                       s.maneuver_kind, s.command_accel, cmd, C.POLICY_DT,
                                       C.SPRINT_LOW_COMMAND, C.SPRINT_TURN_RATE)
            cmd_next = jp.where(s.sprint, scheduled, cmd_next)
        cmd_next = cmd_next.at[0].set(jp.where(s.typ == 1, jp.clip(cmd_next[0], 0.3, jp.where(s.sprint, C.SPRINT_STAIR_CMD_MAX, C.STAIR_COMMAND_MAX)), cmd_next[0]))
        cmd_next = cmd_next.at[0].set(jp.where(s.sprint & (s.typ != self.flat_type), jp.minimum(cmd_next[0], C.SPRINT_TERRAIN_CMD_MAX), cmd_next[0]))   # MK7 (M6)
        if C.SPRINT_DRIVER_PROB > 0:
            # the same lane-keeping driver the farm score uses: aim back at the centre line, within the yaw limit,
            # with a slow wander of the line so turn commands are exercised even when the robot drives straight
            t_s = s.step.astype(jp.float32) * C.POLICY_DT
            offset = C.DRIVER_WANDER * jp.sin(2.0 * jp.pi * t_s / C.DRIVER_WANDER_PERIOD + 6.2832 * jp.mod(s.x0 * 0.37, 1.0))
            want = jp.clip(-C.DRIVER_KP_LAT * (cross_track - offset), -C.DRIVER_MAX_CORR, C.DRIVER_MAX_CORR)
            err_y = want - (yaw1 - s.ref_yaw)
            err_y = jp.arctan2(jp.sin(err_y), jp.cos(err_y))
            drv_wz = jp.clip(C.DRIVER_KP_HEAD * err_y, -C.DRIVER_WZ_MAX, C.DRIVER_WZ_MAX)
            use_drv = s.drv & (cmd_next[0] > 0.1) & (s.maneuver_kind < 2)
            cmd_next = cmd_next.at[2].set(jp.where(use_drv, drv_wz, cmd_next[2]))
        command_changed = jp.any(jp.abs(cmd_next - cmd) > 1e-5)
        cmd_steps_next = jp.where(command_changed, 0, new_cmd_steps)
        # Update reference heading if turning or when resampling a new command segment
        # Do not forgive accumulated yaw every five seconds during a constant dash.
        relatch = (resample & (~s.sprint)) | ((w_zero < 0.5) & (~s.drv))
        ref_yaw_next = jp.where(relatch, yaw1, s.ref_yaw)
        ref_xy_next = jp.where(relatch, dx.qpos[:2], s.ref_xy)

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
        # Stride clock. Runs at the scheduled frequency; PHASE_RESYNC pulls it toward the phase measured from
        # the legs, so in closed-loop stages the clock (critic input, estimator target) follows the real gait.
        _, f_now, _ = G.stride_params(alpha, self.g)
        phi_next = s.phi + f_now * C.POLICY_DT
        if C.PHASE_RESYNC > 0.0:
            ph_err = self._phase_from_legs(q, v_sweep, f_now) - phi_next
            ph_err = ph_err - jp.round(ph_err)
            phi_next = phi_next + jp.where(alpha > 0.3, C.PHASE_RESYNC * C.POLICY_DT * ph_err, 0.0)
        phi_next = G.wrap01(jp, phi_next)
        s_next = s._replace(
            phi=phi_next, prev_contact=contact_now, sat_run=sat_run,
            dx=dx, key=k_next, cmd=cmd_next, prev_act=a, prev_prev_act=s.prev_act, prev3_act=s.prev_prev_act, hist=hist,
            step=new_step, cmd_steps=cmd_steps_next, mu_eff=mu_eff, push_countdown=countdown,
            push_left=push_left, push_force=push_force, err_acc=err_acc,
            prev_vx=vel[0], ref_yaw=ref_yaw_next, ref_xy=ref_xy_next,
            profile_step=profile_step_next,
        )
        # Bootstrap artificial cutoffs from the physical state BEFORE auto-reset.
        # Do not use the reset episode's value or the previous state's value.
        _, terminal_critic, _ = self._observe(s_next, k_noise, wheel_z, wground, scan)
        metrics["terminal_critic_obs"] = terminal_critic
        metrics["terminal_actor_obs"] = s_next.hist.reshape(-1)
        s_reset, _, _, _ = self._reset_one(mx, k_reset, level, lvl_next, False)
        s_out = jax.tree_util.tree_map(lambda r_, n_: jp.where(done, r_, n_), s_reset, s_next)
        s_out = s_out._replace(key=k_next)

        # observation of the state the policy sees next
        wg_o = jp.where(done, jp.zeros(4), wground)
        scan_o = jp.where(done, jp.zeros_like(scan), scan)
        wz_o = jp.where(done, self.d0.xpos[self.wheel_body_ids, 2], wheel_z)
        obs, critic_obs, aux = self._observe(s_out, k_noise, wz_o, wg_o, scan_o)
        return s_out, obs, critic_obs, aux, reward, terminated, truncated, metrics
