"""MK9 batched MJX environment (MK8_Stable + hardware adaptation, see constants "MK9: hardware adaptation"): the robust rolling policy (stand, roll 0-3 m/s, turn, sidewalk, recover from pushes).

Derived from the MK7 sprint env (same physics core: official DC-motor law on all 16 joints, 200 Hz physics, 50 Hz policy,
rolling resistance, per-wheel friction patches, wheel spheres on a heightfield), with everything sprint-specific removed
(no stride feed-forward, no phase clock, no dash curriculum) and these additions, each tied to an organiser criterion:

  commands   7 modes (stand, cruise, cruise+turn, turn in place, sidewalk, omni, reverse); half the changes are steps, half
             ramps, so the policy learns to answer a sudden command without a jerk.            [tracking, no sudden motion]
  pushes     force applied at the body CoM, at a hip (side of the body) or at a random point of the trunk, with the torque
             r x F about the CoM; single pushes or bursts 1-3 s apart; impulse up to 32 N s; any time, also while moving;
             some from above.                                                                   [250 N repeated pushes, hip hits]
  motors     leg strength 0.6-1.0 of the official curve (hardware motors are derated), wheels 0.8-1.05.  [do not rely on peak torque]
  sensors    official noise + a per-episode gyro bias.                                          [sim2real]
  rewards    posture (hip side joint at 0, near-stance height, firm stance at zero command), smoothness (action rate,
             second difference, joint acceleration), collision margins (knee, same-side and left-right wheels), no sliding,
             effort (energy, derated-torque barrier).                                           [deployability gate]

Self-contact is not simulated by MJX (only the 4 wheels touch the ground), so the distance margins below are the only
protection against self-collision in training; validation/compliance.py checks real contacts in CPU MuJoCo.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jp
import mujoco
import numpy as np
import torch
from mujoco import mjx

from pathlib import Path

import constants as C
import stepgait as SG
import terrain as T
from mjx_model import build_mj_model

SCAN_FWD = (0.25, 0.6, 1.0, 1.5, 2.1)
SCAN_LAT = (-0.35, 0.0, 0.35)
HERE = Path(__file__).resolve().parent
N_MODES = len(C.MODES)
PERM12 = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)      # leg joints FL<->FR, RL<->RR
SIGN12 = (-1.0, 1.0, 1.0) * 4                        # hip side joint flips
assert tuple(T.TYPES) == tuple(C.TERRAIN_TYPES), (T.TYPES, C.TERRAIN_TYPES)
assert len(C.MODE_PROBS) == N_MODES and abs(sum(C.MODE_PROBS) - 1.0) < 1e-6
assert len(C.TYPE_PROBS) == T.NTYPES and abs(sum(C.TYPE_PROBS) - 1.0) < 1e-6


class EnvState(NamedTuple):
    dx: mjx.Data
    key: jax.Array
    cmd: jax.Array            # (3,) command the policy sees now (ramped)
    cmd_tgt: jax.Array        # (3,) command target of this segment
    cmd_rate: jax.Array       # (3,) ramp rate per axis; 0 = step
    mode: jax.Array           # () command mode index (metrics only; rewards read the command itself)
    seg_len: jax.Array        # () steps of this command segment
    prev_act: jax.Array
    prev_prev_act: jax.Array
    prev3_act: jax.Array
    hist: jax.Array           # (H, 60) noisy actor frames, oldest first
    step: jax.Array
    cmd_steps: jax.Array
    friction: jax.Array
    patch: jax.Array
    mu_eff: jax.Array         # (4,)
    payload: jax.Array
    com: jax.Array            # (3,)
    lag: jax.Array
    crr: jax.Array
    tc: jax.Array
    leg_k: jax.Array          # leg motor strength (derating)
    wheel_k: jax.Array
    kp_k: jax.Array
    kd_k: jax.Array
    v_supply: jax.Array
    spd_k: jax.Array          # MK9: leg no-load speed factor
    w_vnl: jax.Array          # MK9: wheel no-load speed, rad/s
    gam: jax.Array            # MK9: leg curve shape exponent
    gam_w: jax.Array          # MK9: wheel curve shape exponent
    sublag: jax.Array         # MK9: extra actuation delay in physics sub-steps
    hw_desc: jax.Array        # MK9: (6,) hardware descriptor the actor sees (zeros = unknown)
    m_alpha: jax.Array        # MK9: blend toward the organisers' measured leg curve (MEAS_CURVE)
    brk_k: jax.Array          # MK9: leg braking-side capacity factor (MEAS_CURVE)
    prev_contact: jax.Array   # MK9 sprint: (4,) wheel contact at the previous step
    st_cnt: jax.Array         # MK9 sprint: (4,) steps the wheel has been on the ground
    prev_wz: jax.Array        # MK9 sprint: (4,) wheel-centre height at the previous step
    prev_vz: jax.Array        # MK9 sprint: () body vertical velocity at the previous step
    sub_c: jax.Array          # MK9 sprint: (4,) wheel contact at the last PHYSICS sub-step (5 ms)
    sub_run: jax.Array        # MK9 sprint: (4,) sub-steps the wheel has been on the ground
    gyro_bias: jax.Array      # (3,)
    push_mode: jax.Array      # 0 none, 1 single, 2 burst
    push_countdown: jax.Array
    push_left: jax.Array
    push_force: jax.Array     # (3,) world frame
    push_off: jax.Array       # (3,) application point relative to the base CoM, base frame
    since_push: jax.Array     # steps since the last push ended
    lvl: jax.Array
    typ: jax.Array
    x0: jax.Array
    yc: jax.Array
    err_acc: jax.Array
    ref_yaw: jax.Array
    ref_xy: jax.Array         # (2,)
    sat_run: jax.Array        # (16,)
    prev_dq: jax.Array        # (16,)
    age: jax.Array            # () steps since this episode's reset (the reset state skips mjx.forward: xpos is stale until the first step)
    step_phase: jax.Array     # () stepping reference phase for the CURRENT observation (stepgait.py; the policy keeps the same state)
    step_gate: jax.Array      # () stepping reference gate 0..1 for the current observation


def motor_limits(r, sat, eff, gam):
    """Generalised organiser DC law at r = v / no_load (already corner-clipped): drive capacity stall * (1 - r^gam) on
    0 <= r <= 1, linear elsewhere (braking = the flipped curve, past no-load the motor must brake). gam = 1 is exactly the
    official law (selftest). Returns (hi, lo)."""
    def top(x):
        f = jp.where((x >= 0.0) & (x <= 1.0), jp.power(jp.clip(x, 0.0, 1.0), gam), x)
        return jp.minimum(sat * (1.0 - f), eff)
    return top(r), -top(-r)


def _torch(x: jax.Array) -> torch.Tensor:
    return torch.from_dlpack(x)


def _yaw(qpos):
    qw, qx, qy, qz = qpos[3], qpos[4], qpos[5], qpos[6]
    return jp.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


class MjxEnv:
    def __init__(self, num_envs: int, device: str = "cuda", seed: int = 0):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.mj_model = build_mj_model()
        self.mx = mjx.put_model(self.mj_model)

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

        self.nrow, self.ncol = int(m.hfield_nrow[0]), int(m.hfield_ncol[0])
        self.hmax = float(m.hfield_size[0, 2])
        self.dxc = 2.0 * float(m.hfield_size[0, 0]) / (self.ncol - 1)
        self.dyc = 2.0 * float(m.hfield_size[0, 1]) / (self.nrow - 1)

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

        # MK9 sprint reference gaits (absolute leg joint angles / velocities per phase bin) + their mirror images
        ref = np.load(HERE / C.SPRINT_REFS)
        self.ref_q, self.ref_dq = jp.array(ref["q"]), jp.array(ref["dq"])          # (R, K, 12)
        self.ref_c, self.ref_v = jp.array(ref["contact"]), jp.array(ref["v"])      # (R, K, 4), (R,)
        self.ref_qraw, self.ref_wdq = jp.array(ref["q_raw"]), jp.array(ref["wdq"])  # spawn: unclamped joints, wheel spin

        self.flat_type = T.TYPES.index("flat")
        self._reset_all = jax.jit(jax.vmap(self._reset_first, in_axes=(None, 0)))
        self._step_all = jax.jit(jax.vmap(self._step_one, in_axes=(None, 0, 0, None)))
        self.rw_names = list(C.REWARD_WEIGHTS)                    # reward weights are a runtime input (curricula: train.py REWARD_RAMP)
        self.wvec = jp.array([float(C.REWARD_WEIGHTS[n]) for n in self.rw_names], dtype=jp.float32)
        self._key = jax.random.PRNGKey(seed)
        self.state: EnvState | None = None

    # ------------------------------------------------------------------ public
    def reset(self):
        self._key, sub = jax.random.split(self._key)
        keys = jax.random.split(sub, self.num_envs)
        self.state, obs, critic_obs, aux = self._reset_all(self.mx, keys)
        return _torch(obs), _torch(critic_obs), {k: _torch(v) for k, v in aux.items()}

    def step(self, actions: torch.Tensor):
        a = jax.dlpack.from_dlpack(actions.detach().float().contiguous())
        out = self._step_all(self.mx, self.state, a, self.wvec)
        self.state, obs, critic_obs, aux, rew, term, trunc, metrics = out
        return (_torch(obs), _torch(critic_obs), {k: _torch(v) for k, v in aux.items()},
                _torch(rew), _torch(term), _torch(trunc), {k: _torch(v) for k, v in metrics.items()})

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
        wxy = dx.xpos[self.wheel_body_ids, 0:2]
        kxy = dx.xpos[self.calf_body_ids, 0:2]
        wground = self._height(mx, wxy[:, 0], wxy[:, 1])
        kground = self._height(mx, kxy[:, 0], kxy[:, 1])
        yaw = _yaw(dx.qpos)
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
    def _sample_cmd(key):
        """Returns (mode, target command (3,), ramp rates (3,), segment length). Physics-limited turn while moving: wz <= A_LAT / v."""
        k = jax.random.split(key, 12)
        u = lambda kk, lo, hi: jax.random.uniform(kk, minval=lo, maxval=hi)
        sgn = lambda kk: jp.where(jax.random.uniform(kk) < 0.5, -1.0, 1.0)
        mode = jax.random.choice(k[0], N_MODES, p=jp.array(C.MODE_PROBS))
        vx_c = u(k[1], 0.3, C.VX_MAX)
        hi = jax.random.uniform(jax.random.fold_in(k[1], 3)) < C.CRUISE_HI_PROB        # MK9: extra share of fast cruise commands
        vx_c = jp.where(hi, u(jax.random.fold_in(k[1], 5), C.CRUISE_HI_VX, C.VX_MAX), vx_c)
        wz_lim = jp.minimum(C.WZ_MAX, C.A_LAT_MAX / jp.maximum(vx_c, 0.5))
        wz_t = sgn(k[3]) * u(k[2], 0.1, 1.0) * wz_lim
        wz_turn = sgn(k[3]) * u(k[2], 0.2, C.WZ_MAX)
        vy_side = sgn(k[4]) * u(k[5], 0.1, C.VY_MAX)
        omni = jp.array([u(k[1], C.VX_MIN, 0.6), u(k[5], -0.3, 0.3), u(k[2], -0.5, 0.5)])     # slow omni: stepping (vy) while rolling (vx)
        rev = u(k[1], C.VX_MIN, -0.1)
        z = jp.zeros(())
        k2 = jax.random.split(k[11], 3)
        sprint = jp.array([u(k2[0], *C.SPRINT_VX), u(k2[1], -C.SPRINT_VY, C.SPRINT_VY), u(k2[2], -C.SPRINT_WZ, C.SPRINT_WZ)])
        table = jp.stack([jp.array([z, z, z]), jp.array([vx_c, z, z]), jp.array([vx_c, z, wz_t]), jp.array([z, z, wz_turn]),
                          jp.array([z, vy_side, z]), omni, jp.array([rev, z, z]), sprint])
        tgt = table[mode]
        is_step = jax.random.uniform(k[6]) < C.CMD_STEP_PROB
        rates = jp.array([u(k[7], *C.CMD_ACCEL), u(k[8], *C.CMD_ACCEL), u(k[9], *C.CMD_YAW_ACCEL)])
        rate = jp.where(is_step, jp.zeros(3), rates)
        seg = jax.random.randint(k[10], (), C.CMD_RESAMPLE_STEPS[0], C.CMD_RESAMPLE_STEPS[1] + 1)
        return mode, tgt, rate, seg

    @staticmethod
    def _advance_cmd(cmd, tgt, rate):
        stepd = jp.clip(tgt - cmd, -rate * C.POLICY_DT, rate * C.POLICY_DT)
        return jp.where(rate > 0.0, cmd + stepd, tgt)

    @staticmethod
    def _meas_blend(dq, hi, lo, s, strength, leg_mask):
        """Legs: (1 - a) * official law + a * organisers' measured curve, then the braking side x brk_k. Wheels untouched."""
        tsc = jp.array([1.0, 1.0, 2.0, 0.0] * 4)              # knee: 2x torque ...
        wsc = jp.array([1.0, 1.0, 2.0, 1.0] * 4)              # ... at half speed
        a0, a1, a2 = C.MEAS_POLY
        P = C.MEAS_PLATEAU
        tk = tsc * strength * s.v_supply
        w = jp.abs(dq) * wsc / (s.spd_k * s.v_supply)
        wq = jp.minimum(w, 28.0)                              # held flat past 28 rad/s, as the evaluator table
        drive = tk * jp.clip(jp.minimum(P, a0 - a1 * wq - a2 * wq * wq), -P, P)
        brake = tk * P
        hi_m = jp.where(dq >= 0.0, drive, brake)
        lo_m = -jp.where(dq <= 0.0, drive, brake)
        a = leg_mask * s.m_alpha
        hi = (1.0 - a) * hi + a * hi_m
        lo = (1.0 - a) * lo + a * lo_m
        bk = 1.0 - leg_mask * (1.0 - s.brk_k)
        hi = jp.where(dq < 0.0, hi * bk, hi)
        lo = jp.where(dq > 0.0, lo * bk, lo)
        return hi, lo

    def _sample_dr(self, key):
        k = jax.random.split(key, 20)
        u = lambda kk, lo, hi: jax.random.uniform(kk, minval=lo, maxval=hi)
        friction = u(k[0], *C.FRICTION_RANGE)
        patch = u(k[1], *C.PATCH_DEPTH_RANGE)
        nominal = jax.random.uniform(k[2]) < C.NOMINAL_ENV_PROB
        payload = jp.where(nominal, 0.0, u(k[3], *C.PAYLOAD_RANGE))
        com_xy = jax.random.uniform(k[4], (2,), minval=-C.COM_XY_RANGE, maxval=C.COM_XY_RANGE)
        com = jp.where(nominal, jp.zeros(3), jp.concatenate([com_xy, u(k[5], *C.COM_Z_RANGE)[None]]))
        lag = jax.random.choice(k[6], jp.array([0, 1, 2, 3]), p=jp.array(C.LAG_PROBS))
        crr = jp.where(jax.random.uniform(k[7]) < C.CRR_ZERO_PROB, 0.0, u(k[8], *C.CRR_RANGE))
        tc = u(k[9], *C.SOLREF_RANGE)
        leg_k = jp.where(nominal, 1.0, u(k[10], *C.LEG_STRENGTH_RANGE))
        wheel_k = jp.where(nominal, 1.0, u(k[11], *C.WHEEL_STRENGTH_RANGE))
        kp_k = u(k[12], *C.GAIN_SCALE_RANGE)
        kd_k = u(k[13], *C.GAIN_SCALE_RANGE)
        v_supply = jp.where(nominal, 1.0, u(k[14], *C.SUPPLY_VOLTAGE_RANGE))
        gyro_bias = jax.random.uniform(k[15], (3,), minval=-C.GYRO_BIAS, maxval=C.GYRO_BIAS)
        k2 = jax.random.split(k[19], 8)
        spd_k = jp.where(nominal, 1.0, u(k2[0], *C.LEG_SPEED_RANGE))
        w_vnl = jp.where(nominal, 45.0, u(k2[1], *C.WHEEL_NOLOAD_RANGE))
        gam = jp.where(nominal | C.MEAS_CURVE, 1.0, u(k2[2], *C.LEG_GAMMA_RANGE))
        k3 = jax.random.split(k2[7], 2)
        m_alpha = jp.where(nominal | (not C.MEAS_CURVE), 0.0, u(k3[0], *C.MEAS_ALPHA_RANGE))
        brk_k = jp.where(nominal | (not C.MEAS_CURVE), 1.0, u(k3[1], *C.BRAKE_K_RANGE))
        gam_w = jp.where(nominal, 1.0, u(k2[3], *C.WHEEL_GAMMA_RANGE))
        sublag = jax.random.choice(k2[4], jp.arange(len(C.SUBLAG_PROBS)), p=jp.array(C.SUBLAG_PROBS))
        lat_ms = lag.astype(jp.float32) * C.POLICY_DT * 1000.0 + sublag.astype(jp.float32) * C.SIM_DT * 1000.0
        known = jax.random.uniform(k2[5]) < C.HW_KNOWN_PROB
        desc = jp.array([1.0, (leg_k - 0.8) / 0.2, (spd_k - 0.925) / 0.125, (wheel_k - 0.925) / 0.125, (w_vnl - 50.0) / 10.0,
                         (lat_ms - 30.0) / 30.0])
        desc = desc + jp.concatenate([jp.zeros(1), jax.random.uniform(k2[6], (5,), minval=-C.HW_DESC_NOISE, maxval=C.HW_DESC_NOISE)])
        hw_desc = jp.where(known, desc, jp.zeros(C.HW_DESC_DIM))
        push_mode = jax.random.choice(k[16], jp.array([0, 1, 2]), p=jp.array(C.PUSH_MODE_PROBS))
        first = jax.random.randint(k[17], (), C.PUSH_FIRST[0], C.PUSH_FIRST[1] + 1)
        countdown = jp.where(push_mode == 0, jp.int32(10 ** 6), first)
        return dict(friction=friction, patch=patch, payload=payload, com=com, lag=lag, crr=crr, tc=tc, leg_k=leg_k,
                    wheel_k=wheel_k, kp_k=kp_k, kd_k=kd_k, v_supply=v_supply, gyro_bias=gyro_bias, push_mode=push_mode,
                    spd_k=spd_k, w_vnl=w_vnl, gam=gam, gam_w=gam_w, sublag=sublag, hw_desc=hw_desc, m_alpha=m_alpha, brk_k=brk_k,
                    push_countdown=countdown)

    def _sample_push(self, key, R):
        """Force (world, (3,)), application point relative to the base CoM (base frame), duration (steps)."""
        k = jax.random.split(key, 10)
        u = lambda kk, lo, hi: jax.random.uniform(kk, minval=lo, maxval=hi)
        J = u(k[0], *C.PUSH_IMPULSE)
        F = u(k[1], *C.PUSH_FORCE)
        steps = jp.clip(jp.round(J / (F * C.POLICY_DT)), C.PUSH_STEPS[0], C.PUSH_STEPS[1]).astype(jp.int32)
        az = u(k[2], 0.0, 2.0 * jp.pi)
        fz = jp.where(jax.random.uniform(k[3]) < C.PUSH_DOWN_PROB, -u(k[4], 0.0, C.PUSH_DOWN_FRAC) * F, 0.0)
        f_w = jp.array([F * jp.cos(az), F * jp.sin(az), fz])
        f_b = R.T @ f_w
        site = jax.random.choice(k[5], jp.array([0, 1, 2]), p=jp.array(C.PUSH_SITE_PROBS))
        # a hit at a hip lands on the side of the body the force comes from (front or rear hip at random)
        hips = jp.array(C.HIP_SITES)
        front = jax.random.uniform(k[6]) < 0.5
        side_y = jp.where(f_b[1] > 0.0, -1.0, 1.0)            # force toward +y is applied on the -y side
        hip = hips[jp.where(front, 0, 2)] * jp.array([1.0, side_y, 1.0])
        box = jax.random.uniform(k[7], (3,), minval=-1.0, maxval=1.0) * jp.array(C.TRUNK_BOX)
        off = jp.where(site == 0, jp.zeros(3), jp.where(site == 1, hip, box))
        return f_w, off, steps

    @staticmethod
    def _rim(dx):
        return jp.mean(jp.maximum(dx.qvel[6:22][jp.array(C.WHEEL_IDX)], 0.0)) * C.WHEEL_RADIUS

    # ------------------------------------------------------------- observation
    def _frame(self, dx, cmd, prev_act, key, noisy: bool, gyro_bias):
        gyro = dx.sensordata[0:3]
        qw, qx, qy, qz = dx.qpos[3], dx.qpos[4], dx.qpos[5], dx.qpos[6]
        grav = -jp.array([2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)])
        qrel = dx.qpos[7:23] - jp.array(C.DEFAULT_JOINT_POS)
        dq = dx.qvel[6:22]
        if noisy:
            k = jax.random.split(key, 4)
            un = lambda kk, n, a: jax.random.uniform(kk, (n,), minval=-a, maxval=a)
            gyro = gyro + gyro_bias + un(k[0], 3, C.NOISE_ANG_VEL)
            grav = grav + un(k[1], 3, C.NOISE_GRAVITY)
            qrel = qrel + un(k[2], 16, C.NOISE_JOINT_POS)
            dq = dq + un(k[3], 16, C.NOISE_JOINT_VEL)
        qrel = qrel * jp.array(C.LEG_MASK)
        return jp.concatenate([cmd, gyro * C.ANG_VEL_SCALE, grav, qrel, dq * C.JOINT_VEL_SCALE, prev_act, jp.array(C.POSE_CMD)])

    def _slip(self, dx):
        vx = dx.sensordata[3]
        rim = dx.qvel[6:22][jp.array(C.WHEEL_IDX)] * C.WHEEL_RADIUS
        return jp.clip(jp.abs(rim - vx) / jp.maximum(jp.abs(vx), 1.0), 0.0, 1.0)

    @staticmethod
    def _recover(since_push):
        return jp.clip((since_push - C.RECOVER_DELAY) / C.RECOVER_RAMP, 0.0, 1.0)

    def _priv_aux(self, s: EnvState, wheel_z, wground, scan):
        lin_vel = s.dx.sensordata[3:6]
        contact = (wheel_z - wground < C.WHEEL_RADIUS + 0.02).astype(jp.float32)
        fr_n = (jp.mean(s.mu_eff) - 0.8) / 0.4
        on = (s.push_left > 0).astype(jp.float32)
        wterr = (wground - jp.mean(wground)) * 10.0
        priv = jp.concatenate([
            lin_vel, contact, fr_n[None], (s.patch / 0.4)[None], (s.payload / 10.0)[None],
            s.com / jp.array([C.COM_XY_RANGE, C.COM_XY_RANGE, max(C.COM_Z_RANGE[1], 1e-3)]),
            on * s.push_force / 300.0, on * s.push_off / 0.3,
            s.lag.astype(jp.float32)[None], (s.crr / C.CRR_RANGE[1])[None], ((s.tc - 0.025) / 0.015)[None],
            ((s.leg_k * s.v_supply - 0.8) / 0.2)[None], ((s.wheel_k * s.v_supply - 0.92) / 0.13)[None],
            s.gyro_bias / C.GYRO_BIAS if C.GYRO_BIAS > 0 else s.gyro_bias,
            wterr, scan * 10.0, s.cmd_tgt, self._recover(s.since_push)[None],
            jp.sin(2.0 * jp.pi * s.step_phase)[None], jp.cos(2.0 * jp.pi * s.step_phase)[None], s.step_gate[None],
            ((s.spd_k * s.v_supply - 0.9) / 0.15)[None], ((s.w_vnl - 50.0) / 10.0)[None], (((s.m_alpha - 0.5) / 0.5) if C.MEAS_CURVE else ((s.gam - 1.0) / 0.25))[None],
            ((s.gam_w - 1.0) / 0.15)[None], (s.sublag.astype(jp.float32) / 3.0)[None], s.hw_desc[0:1],
        ])
        lat_ms = s.lag.astype(jp.float32) * C.POLICY_DT * 1000.0 + s.sublag.astype(jp.float32) * C.SIM_DT * 1000.0
        aux = {"vel": lin_vel, "slip": self._slip(s.dx), "contact": contact,
               "env": jp.array([fr_n, s.payload / 10.0, s.com[2] / max(C.COM_Z_RANGE[1], 1e-3), s.crr / C.CRR_RANGE[1], (s.tc - 0.025) / 0.015,
                                (s.leg_k * s.v_supply - 0.8) / 0.2, (s.spd_k * s.v_supply - 0.9) / 0.15, (s.wheel_k * s.v_supply - 0.92) / 0.13,
                                (s.w_vnl - 50.0) / 10.0, (lat_ms - 30.0) / 30.0]),
               "terrain": wterr}
        return priv, aux

    def _observe(self, s, key, wheel_z, wground, scan):
        clean = self._frame(s.dx, s.cmd, s.prev_act, key, noisy=False, gyro_bias=s.gyro_bias)
        priv, aux = self._priv_aux(s, wheel_z, wground, scan)
        aux["step_state"] = jp.concatenate([jp.array([s.step_phase, s.step_gate]), s.hw_desc])
        return s.hist.reshape(-1), jp.concatenate([clean, priv]), aux

    # ------------------------------------------------------------------- reset
    def _reset_first(self, mx, key):
        k1, k2 = jax.random.split(key)
        lvl = jax.random.randint(k1, (), C.TERRAIN_MIN_LEVEL, T.LEVELS)
        return self._reset_one(mx, k2, lvl, True)

    def _reset_one(self, mx, key, lvl, randomize_step):
        k = jax.random.split(key, 12)
        dr = self._sample_dr(k[0])
        mode, tgt, rate, seg = self._sample_cmd(k[1])
        lvl = jp.where(jax.random.uniform(k[2]) < C.FLAT_ENV_PROB, jax.random.randint(k[3], (), 0, 3), lvl)
        typ = jax.random.choice(k[4], T.NTYPES, p=jp.array(C.TYPE_PROBS))
        x0 = typ.astype(jp.float32) * T.TILE_X
        yc = lvl.astype(jp.float32) * T.TILE_Y + T.TILE_Y / 2
        px = x0 + 3.0                                         # 4.5 m of room behind (reverse 0.5 m/s x 5 s = 2.5 m)
        py = yc + jax.random.uniform(k[5], minval=-1.0, maxval=1.0)
        yaw = jax.random.uniform(k[6], minval=-0.3, maxval=0.3)
        quat = jp.array([jp.cos(yaw / 2), 0.0, 0.0, jp.sin(yaw / 2)])
        noise = jax.random.uniform(k[7], (16,), minval=-0.03, maxval=0.03) * jp.array(C.LEG_MASK)
        qpos = self.d0.qpos.at[0:3].set(jp.array([px, py, C.SPAWN_HEIGHT])).at[3:7].set(quat)
        qpos = qpos.at[7:23].set(jp.array(C.DEFAULT_JOINT_POS) + noise)
        qvel = jp.zeros_like(self.d0.qvel)
        # MK9 reference-state initialisation (sprint episodes only): start inside the recorded gait at a random phase
        kr = jax.random.split(jax.random.fold_in(k[11], 7), 3)
        rsi = (mode == C.MODES.index("sprint")) & (jax.random.uniform(kr[0]) < C.RSI_PROB)
        ri = jax.random.randint(kr[1], (), 0, self.ref_v.shape[0])
        kk = jax.random.randint(kr[2], (), 0, self.ref_q.shape[1])
        q12, dq12, wdq = self.ref_qraw[ri, kk], self.ref_dq[ri, kk], self.ref_wdq[ri, kk]
        leg = jp.array(C.LEG_IDX)
        q16 = jp.zeros(16).at[leg].set(q12)
        dq16 = jp.zeros(16).at[leg].set(dq12).at[jp.array(C.WHEEL_IDX)].set(wdq)
        t1, t2 = q12[1::3], q12[2::3]
        hub_z = -SG.L1 * jp.cos(t1) - SG.L2 * jp.cos(t1 + t2)                   # wheel centre below the hip axis (planar)
        z_rsi = -jp.min(hub_z) + C.WHEEL_RADIUS + 0.003
        v_rsi = self.ref_v[ri]
        qpos = jp.where(rsi, qpos.at[7:23].set(q16).at[2].set(z_rsi), qpos)
        qvel = jp.where(rsi, qvel.at[0].set(v_rsi * jp.cos(yaw)).at[1].set(v_rsi * jp.sin(yaw)).at[6:22].set(dq16), qvel)
        # MK9 sprint hardening: rolling start in the normal stance (the router hand-over), command ramps from v0 to the sprint target
        kroll = jax.random.split(jax.random.fold_in(k[11], 11), 2)
        roll = (mode == C.MODES.index("sprint")) & (~rsi) & (jax.random.uniform(kroll[0]) < C.ROLL_START_PROB)
        v_roll = jax.random.uniform(kroll[1], minval=C.ROLL_START_V[0], maxval=C.ROLL_START_V[1])
        wq = jp.zeros(16).at[jp.array(C.WHEEL_IDX)].set(v_roll / C.WHEEL_RADIUS)
        qvel = jp.where(roll, qvel.at[0].set(v_roll * jp.cos(yaw)).at[1].set(v_roll * jp.sin(yaw)).at[6:22].set(wq), qvel)
        dx = self.d0.replace(qpos=qpos, qvel=qvel, sensordata=self.d0.sensordata.at[3:6].set(0.0))
        cmd = jp.zeros(3)                                     # every episode starts standing, then the first command arrives (step or ramp)
        cmd = jp.where(rsi, tgt.at[0].set(jp.maximum(tgt[0], v_rsi)), cmd)   # RSI: already at speed, the command too
        tgt = jp.where(rsi, cmd, tgt)
        cmd = jp.where(roll, jp.array([v_roll, 0.0, 0.0]), cmd)
        tgt = jp.where(roll, tgt.at[0].set(jp.maximum(tgt[0], v_roll)), tgt)
        zeros16 = jp.zeros(16)
        start = jp.where(randomize_step, jax.random.randint(k[8], (), 0, C.EPISODE_STEPS), 0)
        mu0 = self._mu_under(dr["friction"], dr["patch"], px, py) * jp.ones(4)
        frame = self._frame(dx, cmd, zeros16, k[9], noisy=True, gyro_bias=dr["gyro_bias"])
        s = EnvState(
            dx=dx, key=k[10], cmd=cmd, cmd_tgt=tgt, cmd_rate=rate, mode=mode, seg_len=seg,
            prev_act=zeros16, prev_prev_act=zeros16, prev3_act=zeros16, hist=jp.tile(frame[None, :], (C.HISTORY_LEN, 1)),
            step=start.astype(jp.int32), cmd_steps=jp.int32(0),
            friction=dr["friction"], patch=dr["patch"], mu_eff=mu0, payload=dr["payload"], com=dr["com"], lag=dr["lag"],
            crr=dr["crr"], tc=dr["tc"], leg_k=dr["leg_k"], wheel_k=dr["wheel_k"], kp_k=dr["kp_k"], kd_k=dr["kd_k"],
            v_supply=dr["v_supply"], gyro_bias=dr["gyro_bias"],
            spd_k=dr["spd_k"], w_vnl=dr["w_vnl"], gam=dr["gam"], gam_w=dr["gam_w"], sublag=dr["sublag"].astype(jp.int32), hw_desc=dr["hw_desc"],
            m_alpha=dr["m_alpha"], brk_k=dr["brk_k"],
            prev_contact=jp.ones(4), st_cnt=jp.full(4, 10.0), prev_wz=jp.zeros(4), prev_vz=jp.float32(0.0),
            sub_c=jp.ones(4), sub_run=jp.full(4, 40.0),
            push_mode=dr["push_mode"], push_countdown=dr["push_countdown"].astype(jp.int32), push_left=jp.int32(0),
            push_force=jp.zeros(3), push_off=jp.zeros(3), since_push=jp.int32(1000),
            lvl=lvl.astype(jp.int32), typ=typ.astype(jp.int32), x0=x0, yc=yc, err_acc=jp.float32(0.0),
            ref_yaw=yaw, ref_xy=jp.array([px, py]), sat_run=zeros16, prev_dq=zeros16, age=jp.int32(0),
            step_phase=jp.float32(0.0), step_gate=SG.gate_next(jp, jp.float32(0.0), cmd, frame[9:25] if C.RECOVERY_STEP else None),
        )
        wheel_z = self.d0.xpos[self.wheel_body_ids, 2]          # d0 was forwarded at the spawn height on the flat start pad
        obs, critic_obs, aux = self._observe(s, k[11], wheel_z, jp.zeros(4), jp.zeros(len(SCAN_FWD) * len(SCAN_LAT)))
        return s, obs, critic_obs, aux

    # -------------------------------------------------------------------- step
    @staticmethod
    def wheel_curve(hw_desc):
        """(stall, no-load, target clip) the limiter assumes: the descriptor's wheel when known, else the official 14 / 45 / 45."""
        known = hw_desc[0] > 0.5
        stall = jp.where(known, 14.0 * (hw_desc[3] * 0.125 + 0.925), 14.0)
        vnl = jp.where(known, hw_desc[4] * 10.0 + 50.0, 45.0)
        return stall, vnl, jp.maximum(vnl, C.WHEEL_TARGET_CLIP)

    @staticmethod
    def _limit_action(action, dq, hw_desc):
        """Wheel drive/brake limiter; identical in model.DeployPolicy. Legs pass through (raw clip only)."""
        a = jp.clip(action, -C.RAW_ACTION_CLIP, C.RAW_ACTION_CLIP)
        scale = jp.array(C.ACTION_SCALE)
        stall, vnl, clip = MjxEnv.wheel_curve(hw_desc)
        w = jp.maximum(dq, 0.0)
        avail = jp.maximum(stall * (1.0 - w / vnl), 0.5)
        vmax = jp.minimum(w + C.WHEEL_SAT_LIMIT * avail / 0.5, clip)
        target = jp.minimum(a * scale, vmax)
        brake_avail = jp.clip(stall * (1.0 + dq / vnl), 0.0, stall)
        vmin = jp.clip(dq - C.WHEEL_BRAKE_LIMIT * brake_avail / 0.5, -clip, clip)
        target = jp.maximum(target, vmin)
        return jp.where(jp.array(C.WHEEL_MASK) > 0.5, target / scale, a)

    def set_weights(self, w: dict) -> None:
        self.wvec = jp.array([float(w.get(n, C.REWARD_WEIGHTS[n])) for n in self.rw_names], dtype=jp.float32)

    def _step_one(self, mx, s: EnvState, action, wvec):
        key, k_reset, k_cmd, k_noise, k_push, k_next = jax.random.split(s.key, 6)
        mm = self._model_for(mx, s)

        a = self._limit_action(action, s.dx.qvel[6:22], s.hw_desc)
        if len(C.SHIM_CORR) == 16:                                  # damping shim, exactly as merged/kd_shim.py applies it at deploy
            a = a + jp.array(C.SHIM_CORR) * s.dx.qvel[6:22]
        if C.ACT_FILTER < 1.0:                                      # leg action low-pass (merged/act_filter.py does the same at deploy)
            a = jp.where(jp.array(C.LEG_MASK) > 0.5, C.ACT_FILTER * a + (1.0 - C.ACT_FILTER) * s.prev_act, a)
        applied = jp.stack([a, s.prev_act, s.prev_prev_act, s.prev3_act], axis=0)[s.lag]
        applied_old = jp.stack([s.prev_act, s.prev_prev_act, s.prev3_act, s.prev3_act], axis=0)[s.lag]   # held during the sub-step delay
        scale = jp.array(C.ACTION_SCALE)
        _, _, wclip = self.wheel_curve(s.hw_desc)
        pos_target = jp.array(C.DEFAULT_JOINT_POS) + scale * applied
        vel_target = jp.clip(scale * applied, -wclip, wclip) * jp.array(C.WHEEL_MASK)
        pos_target_old = jp.array(C.DEFAULT_JOINT_POS) + scale * applied_old
        vel_target_old = jp.clip(scale * applied_old, -wclip, wclip) * jp.array(C.WHEEL_MASK)
        kp, kd = jp.array(C.KP) * s.kp_k, jp.array(C.KD) * s.kd_k
        leg_mask = jp.array(C.LEG_MASK)
        strength = leg_mask * s.leg_k + (1.0 - leg_mask) * s.wheel_k
        sat_base = jp.array(C.SATURATION_EFFORT) * strength
        eff_base = jp.array(C.EFFORT_LIMIT) * strength
        # MK9: no-load speed per joint (leg factor / sampled wheel), scaled by the supply voltage in the sub-step (back-EMF)
        vnl = leg_mask * jp.array(C.VELOCITY_LIMIT) * s.spd_k + (1.0 - leg_mask) * s.w_vnl
        gam_j = leg_mask * s.gam + (1.0 - leg_mask) * s.gam_w

        # push: force at the base CoM plus the torque of its real application point (MuJoCo applies xfrc at the body CoM)
        push_on = s.push_left > 0
        R0 = s.dx.xmat[self.base_id]
        torque = jp.cross(R0 @ s.push_off, s.push_force)
        xfrc = jp.zeros_like(s.dx.xfrc_applied)
        xfrc = xfrc.at[self.base_id, 0:3].set(jp.where(push_on, s.push_force, 0.0)).at[self.base_id, 3:6].set(jp.where(push_on, torque, 0.0))

        wxy0 = s.dx.xpos[self.wheel_body_ids, 0:2]
        wground0 = self._height(mx, wxy0[:, 0], wxy0[:, 1])
        in_contact = (s.dx.xpos[self.wheel_body_ids, 2] - wground0 < C.WHEEL_RADIUS + 0.02).astype(jp.float32)
        normal = (C.ROBOT_MASS + s.payload) * 9.81 / 4.0 * in_contact

        def substep(i, carry):
            dx, sat_pen_acc, pow_acc, tau_sq_acc, _, c_prev, run, short_acc, n_lo = carry
            sat = sat_base * s.v_supply
            eff = eff_base * s.v_supply
            q, dq = dx.qpos[7:23], dx.qvel[6:22]
            held = i < s.sublag
            pt = jp.where(held, pos_target_old, pos_target)
            vt = jp.where(held, vel_target_old, vel_target)
            tau = kp * (pt - q) * leg_mask + kd * (vt - dq)
            vn = vnl * s.v_supply
            v_c = jp.clip(dq, -vn * (1.0 + eff / sat), vn * (1.0 + eff / sat))
            hi, lo = motor_limits(v_c / vn, sat, eff, gam_j)
            if C.MEAS_CURVE:                                    # blend toward the measured leg curve, weaker braking
                hi, lo = self._meas_blend(dq, hi, lo, s, strength, leg_mask)
            tau = jp.clip(tau, lo, hi)
            # torque share of what the (derated) motor can give at this speed, in the direction of the torque
            avail = jp.where(tau >= 0.0, jp.maximum(hi, 1e-3), jp.maximum(-lo, 1e-3))
            ratio = jp.abs(tau) / avail
            sat_pen = jp.sum(jp.square(jp.maximum(0.0, ratio - C.LEG_SAT_LEVEL)) * leg_mask)
            rr = -s.crr * C.WHEEL_RADIUS * normal * jp.tanh(dq[jp.array(C.WHEEL_IDX)])
            qfrc = jp.zeros_like(dx.qfrc_applied).at[self.wheel_dofs].set(rr)
            dx = mjx.step(mm, dx.replace(ctrl=tau, xfrc_applied=xfrc, qfrc_applied=qfrc))
            # MK9: stance length at physics resolution (a wheel bouncing between policy steps looked like one long stance:
            # stage 2a's 1 kHz evaluator stance fell to 7-13 ms while the 50 Hz short_stance count stayed clean)
            wp = dx.xpos[self.wheel_body_ids]
            c = (wp[:, 2] - self._height(mx, wp[:, 0], wp[:, 1]) < C.WHEEL_RADIUS + 0.005).astype(jp.float32)
            lo_ = c_prev * (1.0 - c)
            short_acc = short_acc + lo_ * jp.maximum(0.0, C.SPRINT_STANCE_MIN_SUB - run)
            n_lo = n_lo + lo_
            run = c * (run * c_prev + 1.0)
            return (dx, sat_pen_acc + sat_pen / C.DECIMATION, pow_acc + jp.sum(jp.abs(tau * dq)) / C.DECIMATION,
                    tau_sq_acc + jp.sum(jp.square(tau) * leg_mask) / C.DECIMATION, ratio, c, run, short_acc, n_lo)

        dx, sat_pen_mean, power, tau_sq, ratio_last, sub_c, sub_run, sub_short, sub_lo = jax.lax.fori_loop(
            0, C.DECIMATION, substep, (s.dx, jp.float32(0.0), jp.float32(0.0), jp.float32(0.0), jp.zeros(16), s.sub_c, s.sub_run,
                                       jp.zeros(4), jp.zeros(4)))
        sub_short = sub_short * (s.age > 0)                                     # stale positions right after a reset
        sat_run = (s.sat_run + 1.0) * (ratio_last > 0.8)

        wground, kground, scan = self._terrain_feats(mx, dx)
        wheel_z = dx.xpos[self.wheel_body_ids, 2]
        h_rel = dx.qpos[2] - jp.mean(wground)

        # ---------------- state used by the rewards ----------------
        cmd = s.cmd
        gyro = dx.sensordata[0:3]
        vel = dx.sensordata[3:6]
        qw, qx, qy, qz = dx.qpos[3], dx.qpos[4], dx.qpos[5], dx.qpos[6]
        g_x = -2.0 * (qx * qz - qw * qy)
        g_y = -2.0 * (qy * qz + qw * qx)
        upright = 1.0 - 2.0 * (qx * qx + qy * qy)
        q = dx.qpos[7:23]
        dq = dx.qvel[6:22]
        yaw1 = _yaw(dx.qpos)
        fwd_u = jp.array([jp.cos(yaw1), jp.sin(yaw1)])
        lat_u = jp.array([-jp.sin(yaw1), jp.cos(yaw1)])
        rec = self._recover(s.since_push)

        cmd_norm = jp.linalg.norm(cmd)
        standing = ((cmd_norm < 0.05) & (jp.linalg.norm(s.cmd_tgt) < 0.05)).astype(jp.float32)
        w_zero = (jp.abs(cmd[2]) < 0.05).astype(jp.float32)
        straight = w_zero * (jp.abs(cmd[1]) < 0.05).astype(jp.float32)
        step_mode = ((jp.abs(cmd[1]) > 0.05) | ((jp.abs(cmd[2]) > 0.05) & (jp.abs(cmd[0]) < 0.3))).astype(jp.float32)
        fwd = ((jp.abs(cmd[0]) > 0.2) | (jp.abs(vel[0]) > 0.5)).astype(jp.float32)
        braking = (jp.abs(vel[0]) - jp.abs(cmd[0]) > 0.3).astype(jp.float32)

        contact_now = (wheel_z - wground < C.WHEEL_RADIUS + 0.02).astype(jp.float32)
        clear = wheel_z - wground - C.WHEEL_RADIUS
        air = (clear > 0.02).astype(jp.float32)
        fresh = (s.age > 0).astype(jp.float32)                                    # 0 on the first step after a reset (stale previous positions)
        v_wheel = fresh * (dx.xpos[self.wheel_body_ids, 0:2] - wxy0) / C.POLICY_DT   # (4, 2) wheel-centre ground velocity
        v_long = v_wheel @ fwd_u
        v_lat = v_wheel @ lat_u
        rim = dq[jp.array(C.WHEEL_IDX)] * C.WHEEL_RADIUS
        knee_z = dx.xpos[self.calf_body_ids, 2] - kground
        W = dx.xpos[self.wheel_body_ids]
        d_same = jp.array([jp.linalg.norm(W[0] - W[2]), jp.linalg.norm(W[1] - W[3])])
        d_lr = jp.array([jp.linalg.norm(W[0] - W[1]), jp.linalg.norm(W[2] - W[3])])
        Rb = dx.xmat[self.base_id].reshape(3, 3)
        rear_x = (Rb.T @ (W[2:4] - dx.xpos[self.base_id]).T)[0] + C.HIP_X_REAR      # rear wheel x relative to its hip (body frame, - = behind)

        # ---------------- rewards ----------------
        r = {}
        # tracking: Gaussian core + linear tail (the tail keeps a gradient when the policy is far off, e.g. before it can step)
        v_ref = jp.clip(cmd[0], vel[0] - C.ACS_DV, vel[0] + C.ACS_DV)
        e_vx, e_vy, e_wz = vel[0] - v_ref, vel[1] - cmd[1], gyro[2] - cmd[2]
        r["track_vx"] = jp.exp(-jp.square(e_vx) / 0.04) + 0.5 * jp.maximum(0.0, 1.0 - jp.abs(e_vx) / 2.0)
        r["track_vy"] = jp.exp(-jp.square(e_vy) / 0.01) + 0.5 * jp.maximum(0.0, 1.0 - jp.abs(e_vy) / 0.5)
        r["track_wz"] = jp.exp(-jp.square(e_wz) / 0.0225) + 1.0 * jp.maximum(0.0, 1.0 - jp.abs(e_wz) / 1.0)   # stronger tail: turning was not discovered with 0.5 (300-it test)
        # a pure vx command keeps its heading and line (only while commanded or moving: no on-the-spot correction after a push)
        r["heading_drift"] = fwd * straight * jp.square(jp.sin(yaw1 - s.ref_yaw))
        pd = dx.qpos[:2] - s.ref_xy
        cross_track = -jp.sin(s.ref_yaw) * pd[0] + jp.cos(s.ref_yaw) * pd[1]
        r["lateral_drift"] = fwd * straight * jp.square(jp.clip(cross_track, -1.0, 1.0))
        # smooth_gallop: the same line / heading terms for the gallop, wider (the crab built up metres) and sprint-gated below
        head_err_sq = jp.square(jp.sin(yaw1 - s.ref_yaw))
        xtrack_sq = jp.square(jp.clip(cross_track, -3.0, 3.0))
        # posture
        r["orientation"] = jp.square(g_x) + jp.square(g_y)
        h_t = C.NOMINAL_HEIGHT - C.HEIGHT_DROP * jp.minimum(1.0, jp.abs(cmd[0]) / 3.0)
        # Huber beyond the deadband: quadratic up to 4 cm of excess (value 1), then linear (slope 2 per 4 cm), so a crouched warm start
        # (8-9 cm low, measured) costs ~2-2.5 per second, not the ~16 a pure square would (reward_check.py: it swamped tracking)
        e_h = jp.maximum(0.0, jp.abs(h_rel - h_t) - C.HEIGHT_DEADBAND) / 0.04
        r["base_height"] = jp.where(e_h < 1.0, jp.square(e_h), 2.0 * e_h - 1.0)
        r["lin_vel_z"] = jp.square(vel[2])
        r["ang_vel_xy"] = jp.square(gyro[0]) + jp.square(gyro[1])
        # stepping modes: hips may swing (x0.3) and thigh/calf may lift a leg (x0.5); with full thigh/calf weight the 300-it test
        # learned to lift legs LESS (wheels in the air fell 0.0097 -> 0.0051) and sidewalk never started
        # posture is measured against the stepping reference while stepping (sg > 0), else against the stance pose
        sg = s.step_gate
        ref = SG.leg_offsets(jp, s.step_phase, sg, cmd)
        # geometric reference (where the joints should be); ref["hip"/"thigh"/"calf"] are the load-compensated PD targets
        q_ref = jp.array(C.DEFAULT_JOINT_POS) + jp.stack([ref["hip_geom"], ref["thigh_geom"], ref["calf_geom"], jp.zeros(4)], axis=1).reshape(16)
        hip_mult = jp.ones(16).at[jp.array(C.HIP_IDX)].set(1.0 - (1.0 - C.POSE_STEP_HIP_MULT) * jp.maximum(step_mode, sg))
        speed_relax = 1.0 - C.POSE_SPEED_RELAX * jp.minimum(1.0, jp.abs(cmd[0]) / 3.0)
        hip_mult = hip_mult.at[jp.array([1, 2, 5, 6, 9, 10, 13, 14])].set((1.0 - 0.25 * jp.maximum(step_mode, sg)) * speed_relax)
        pose_err = jp.sum(jp.array(C.POSE_W) * hip_mult * jp.square(q - q_ref))
        r["pose"] = rec * (1.0 + (C.POSE_STAND_MULT - 1.0) * standing) * pose_err
        # hard hip-abduction limit outside stepping (organisers: hip side joint near 0; under payload the base splayed its rear hips)
        r["hip_abd"] = (1.0 - jp.maximum(step_mode, sg)) * jp.sum(jp.square(jp.maximum(0.0, jp.abs(q[jp.array(C.HIP_IDX)]) - C.HIP_ABD_FREE)))
        # stance reset after a push: standing 1-2 s after it ended, every leg joint back within SETTLE_FREE of the stance pose
        in_win = ((s.since_push >= C.SETTLE_WINDOW[0]) & (s.since_push <= C.SETTLE_WINDOW[1])).astype(jp.float32)
        q_err = jp.abs(q - jp.array(C.DEFAULT_JOINT_POS))[jp.array(C.LEG_IDX)]
        r["settle"] = standing * in_win * jp.sum(jp.square(jp.maximum(0.0, q_err - C.SETTLE_FREE)))
        r["stand_motion"] = standing * rec * (jp.square(vel[0]) + jp.square(vel[1]) + 0.1 * jp.square(gyro[2])) / 0.01
        # smoothness
        da = a - s.prev_act
        r["action_rate_legs"] = jp.sum(jp.square(da) * leg_mask)
        r["action_rate_wheels"] = jp.sum(jp.square(da) * (1.0 - leg_mask))
        r["action_smooth"] = jp.sum(jp.square(a - 2.0 * s.prev_act + s.prev_prev_act) * leg_mask)
        r["joint_acc"] = fresh * jp.sum(jp.square((dq - s.prev_dq) / C.POLICY_DT) * leg_mask)
        # effort
        r["energy"] = power
        r["leg_torques"] = tau_sq
        r["torque_sat"] = sat_pen_mean
        r["sat_run"] = jp.sum(jp.square(jp.clip(sat_run - C.SAT_RUN_FREE, 0.0, C.SAT_RUN_CAP)))
        # safety margins (normalised so that reaching the old contact limits costs ~1 per step-second x weight)
        r["knee_clearance"] = jp.sum(jp.square(jp.maximum(0.0, C.KNEE_MARGIN - knee_z) / 0.05))
        r["same_side_clearance"] = jp.sum(jp.square(jp.maximum(0.0, C.SAME_SIDE_MARGIN - d_same) / 0.05))
        r["left_right_clearance"] = jp.sum(jp.square(jp.maximum(0.0, C.LEFT_RIGHT_MARGIN - d_lr) / 0.05))
        viol = jp.maximum(self.soft_lo - q, 0.0) + jp.maximum(q - self.soft_hi, 0.0)
        r["joint_limits"] = jp.sum(viol * leg_mask)
        r["rear_behind"] = jp.sum(jp.square(jp.maximum(0.0, -rear_x - C.REAR_BEHIND_FREE) / 0.05))   # organisers: wheels not behind the hips
        # ground interaction: no skidding of grounded wheels, no sideways sliding (walk, do not slide), equal wheels rolling straight
        r["stance_slip"] = fresh * jp.sum(contact_now * jp.square(v_long - rim))
        r["lateral_slide"] = rec * jp.maximum(w_zero, sg) * jp.sum(contact_now * jp.square(v_lat))   # stepping turns do not slide either
        diff_target = (jp.square(vel_target[3] - vel_target[7]) + jp.square(vel_target[11] - vel_target[15])
                       + 0.5 * jp.square(vel_target[3] - vel_target[11]) + 0.5 * jp.square(vel_target[7] - vel_target[15]))
        r["wheel_target_diff"] = rec * straight * (1.0 - braking) * (1.0 - jp.maximum(step_mode, sg)) * diff_target
        n_air = jp.sum(air)
        swing_ref = ref["swing"].astype(jp.float32)
        r["swing_clearance"] = sg * (n_air <= 2.0).astype(jp.float32) * jp.sum(swing_ref * air * jp.minimum(clear, C.CLEARANCE_TARGET) / C.CLEARANCE_TARGET)
        r["contact_sched"] = sg * jp.mean(jp.where(ref["swing"], air, contact_now))       # wheel off the ground in reference swing, on it in stance

        # ---------------- MK9 sprint terms (weights 0 in the base; gated by the forward command) ----------------
        g_sp = jp.clip((cmd[0] - C.SPRINT_GATE_V[0]) / (C.SPRINT_GATE_V[1] - C.SPRINT_GATE_V[0]), 0.0, 1.0)
        first = contact_now * (1.0 - s.prev_contact) * fresh                  # touchdown this step
        liftoff = s.prev_contact * (1.0 - contact_now) * fresh
        st_new = contact_now * (s.st_cnt * s.prev_contact + 1.0)
        wz_dot = fresh * (wheel_z - s.prev_wz) / C.POLICY_DT
        az = fresh * (dx.qvel[2] - s.prev_vz) / C.POLICY_DT
        w_spin = dq[jp.array(C.WHEEL_IDX)]
        leg12 = jp.array(C.LEG_IDX)
        q12, dq12 = q[leg12], dq[leg12]
        ri = jp.argmin(jp.abs(self.ref_v - cmd[0]))
        Rq, Rdq, Rc = self.ref_q[ri], self.ref_dq[ri], self.ref_c[ri]

        def prior(qq, dd, cc):
            d2 = jp.sum(jp.square(qq[None] - Rq), -1) + 0.01 * jp.sum(jp.square(dd[None] - Rdq), -1)
            kk = jp.argmin(d2)                                                 # phase-free: nearest point of the reference cycle
            return (0.45 * jp.exp(-jp.mean(jp.square(qq - Rq[kk])) / C.PRIOR_Q_STD ** 2)
                    + 0.35 * jp.exp(-jp.mean(jp.square(dd - Rdq[kk])) / C.PRIOR_DQ_STD ** 2)
                    + 0.20 * (1.0 - jp.mean(jp.abs(cc - Rc[kk]))))
        p12, s12 = jp.array(PERM12), jp.array(SIGN12)
        prior_raw = jp.maximum(prior(q12, dq12, contact_now), prior(q12[p12] * s12, dq12[p12] * s12, contact_now[jp.array([1, 0, 3, 2])]))
        r["ref_prior"] = g_sp * prior_raw                                      # max over the gait and its mirror: symmetric reward
        r["sprint_speed"] = g_sp * jp.square(jp.clip(jp.minimum(vel[0], cmd[0]) - C.SPRINT_GATE_V[0], 0.0, 4.0))
        r["sprint_over"] = g_sp * jp.square(jp.clip(vel[0] - cmd[0] - C.SPRINT_OVER_FREE, 0.0, 3.0))   # speed tracking: overspeed
        # gallop straightness: non-saturating lateral-speed and yaw-rate errors (track_vy / track_wz saturate beyond ~0.2: it crabbed)
        r["sprint_lat"] = g_sp * (jp.square(jp.clip(e_vy, -2.0, 2.0)) + 0.5 * jp.square(jp.clip(e_wz, -2.0, 2.0)))
        r["sprint_head"] = g_sp * straight * head_err_sq                      # heading off the latched line direction
        r["sprint_xtrack"] = g_sp * straight * xtrack_sq                      # metres off the latched line (to 3 m)
        dq_leg = (dq - s.prev_dq)[jp.array(C.LEG_IDX)] / C.POLICY_DT
        r["sprint_jerk"] = g_sp * jp.sum(jp.square(dq_leg)) * 1e-4            # leg joint acceleration in the gallop (violent legs)
        r["progress"] = (cmd[0] >= 1.0).astype(jp.float32) * jp.clip(vel[0], -1.0, cmd[0]) / jp.maximum(cmd[0], 1.0)
        w_tgt = C.SPRINT_PRESPIN * s.w_vnl * s.v_supply
        spin = 0.5 * jp.clip(w_spin / w_tgt, 0.0, 1.0) + 0.5 * jp.exp(-jp.square((w_spin - w_tgt) / 4.0))
        r["wheel_prespin"] = g_sp * jp.sum(air * spin) / 4.0
        r["td_skid"] = g_sp * jp.sum(first * jp.square(jp.clip(v_long - rim - 0.15, 0.0, 4.0)))
        r["stance_retract"] = g_sp * jp.sum(contact_now * jp.clip(dq[jp.array([1, 5, 9, 13])] / 12.0, 0.0, 1.0)) / 4.0
        r["short_stance"] = g_sp * jp.sum(sub_short)                           # missing sub-steps (5 ms) below SPRINT_STANCE_MIN_SUB
        r["landing"] = g_sp * jp.sum(first * jp.square(jp.minimum(wz_dot, 0.0)))
        r["vert_accel"] = g_sp * jp.square(jp.maximum(0.0, jp.abs(az) - C.SPRINT_AZ_FREE)) / 100.0
        r["hip_excess"] = g_sp * jp.sum(jp.square(jp.maximum(0.0, jp.abs(q[jp.array(C.HIP_IDX)]) - C.SPRINT_HIP_FREE)))

        reward = sum(wvec[i] * r[n] for i, n in enumerate(self.rw_names)) * C.POLICY_DT

        # ---------------- termination / truncation ----------------
        finite = jp.all(jp.isfinite(dx.qpos)) & jp.all(jp.isfinite(dx.qvel))
        terminated = ((upright < C.MAX_TILT_COS) | (h_rel < C.MIN_BASE_Z) | (h_rel > C.MAX_BASE_Z)
                      | jp.any(knee_z < C.MIN_KNEE_Z) | (~finite))
        if C.SAME_SIDE_TERM > 0.0:                                              # MJX has no self-contact: FK distance termination
            terminated = terminated | (jp.min(d_same) < C.SAME_SIDE_TERM)
        stall = jp.zeros((), bool)
        if C.STALL_TERM_V > 0.0:                                                # sprint hardening: the "freeze" ends the episode
            stall = (s.cmd_steps > C.STALL_GRACE) & (cmd[0] >= C.STALL_CMD_MIN) & (vel[0] < C.STALL_TERM_V)
            terminated = terminated | stall
        reward = jp.where(terminated, reward + C.TERMINATION_PENALTY, reward)
        reward = jp.nan_to_num(reward, nan=C.TERMINATION_PENALTY, posinf=0.0, neginf=C.TERMINATION_PENALTY)
        new_step = s.step + 1
        dist = dx.qpos[0] - s.x0
        out_of_tile = (dist > T.TILE_X - 4.0) | (dist < -1.5) | (jp.abs(dx.qpos[1] - s.yc) > T.TILE_Y / 2 - 0.7)
        timeout = new_step >= C.EPISODE_STEPS
        truncated = (timeout | out_of_tile) & (~terminated)
        done = terminated | truncated

        # ---------------- terrain curriculum (per env): promoted on a full, well-tracked episode, demoted on a fall ----------------
        err = jp.abs(vel[0] - cmd[0]) + jp.abs(e_vy) + 0.3 * jp.abs(e_wz)
        err_acc = s.err_acc + err
        good = err_acc / jp.maximum(new_step, 1) < C.TERRAIN_GOOD_ERR
        promote = timeout & (~terminated) & good
        lvl_next = jp.clip(s.lvl + promote.astype(jp.int32) - terminated.astype(jp.int32), C.TERRAIN_MIN_LEVEL, T.LEVELS - 1)

        # ---------------- metrics ----------------
        settled = (s.cmd_steps >= C.CMD_SETTLE_STEPS).astype(jp.float32)
        pitch_s = 2.0 * (qw * qy - qz * qx)
        metrics = {
            "mode": s.mode.astype(jp.float32), "settled": settled, "push_on": push_on.astype(jp.float32), "rec": rec,
            "e_vx": jp.abs(vel[0] - cmd[0]), "e_vy": jp.abs(e_vy), "e_wz": jp.abs(e_wz), "vx": vel[0], "cmd_vx": cmd[0],
            "vy": vel[1], "wz": gyro[2], "cmd_vy": cmd[1], "cmd_wz": cmd[2],
            "h_rel": h_rel, "h_err": jp.abs(h_rel - h_t), "hip_abs": jp.mean(jp.abs(q[jp.array(C.HIP_IDX)])), "pose_err": pose_err,
            "knee_min": jp.min(knee_z), "same_min": jp.min(d_same), "lr_min": jp.min(d_lr), "tilt_deg": jp.degrees(jp.arccos(jp.clip(upright, -1.0, 1.0))),
            "pitch_deg": jp.degrees(jp.arcsin(jp.clip(pitch_s, -1.0, 1.0))), "n_air": n_air, "power": power,
            "joint_acc_rms": jp.sqrt(jp.mean(jp.square((dq - s.prev_dq) / C.POLICY_DT)[jp.array(C.LEG_IDX)])),
            "sat80_leg": jp.any((ratio_last > 0.8) & (leg_mask > 0.5)).astype(jp.float32), "lat_slide": jp.sum(contact_now * jp.abs(v_lat)) / 4.0,
            "lvl": s.lvl.astype(jp.float32), "typ": s.typ.astype(jp.float32), "standing": standing, "step_mode": step_mode, "gate": sg,
            "stall": stall.astype(jp.float32), "sprint_g": g_sp, "flight": (n_air >= 4.0).astype(jp.float32), "short_lo": jp.sum((sub_short > 0).astype(jp.float32)),
            "liftoffs": jp.sum(sub_lo), "prior_raw": prior_raw, "td_skid_v": jp.sum(first * jp.maximum(v_long - rim, 0.0)) / jp.maximum(jp.sum(first), 1.0),
            **{"r_" + n: wvec[i] * r[n] for i, n in enumerate(self.rw_names)},
        }

        # ---------------- command schedule ----------------
        new_cmd_steps = s.cmd_steps + 1
        resample = new_cmd_steps >= s.seg_len
        n_mode, n_tgt, n_rate, n_seg = self._sample_cmd(k_cmd)
        mode_next = jp.where(resample, n_mode, s.mode)
        tgt_next = jp.where(resample, n_tgt, s.cmd_tgt)
        rate_next = jp.where(resample, n_rate, s.cmd_rate)
        seg_next = jp.where(resample, n_seg, s.seg_len)
        cmd_next = self._advance_cmd(cmd, tgt_next, rate_next)
        cmd_steps_next = jp.where(resample, 0, new_cmd_steps)
        relatch = resample | (jp.abs(cmd_next[2]) >= 0.05) | (jp.abs(cmd_next[1]) >= 0.05)
        frame = self._frame(dx, cmd_next, a, k_noise, noisy=True, gyro_bias=s.gyro_bias)
        gate_next = SG.gate_next(jp, s.step_gate, cmd_next, frame[9:25] if C.RECOVERY_STEP else None)   # from the observed frame, as DeployPolicy
        phase_next = SG.phase_next(jp, s.step_phase, s.step_gate)
        ref_yaw_next = jp.where(relatch, yaw1, s.ref_yaw)
        ref_xy_next = jp.where(relatch, dx.qpos[:2], s.ref_xy)

        # ---------------- push schedule ----------------
        push_left = jp.maximum(s.push_left - 1, 0)
        countdown = s.push_countdown - 1
        start_push = (countdown <= 0) & (push_left == 0) & (s.push_mode > 0)
        kp1, kp2 = jax.random.split(k_push)
        f_new, off_new, steps_new = self._sample_push(kp1, dx.xmat[self.base_id])
        push_force = jp.where(start_push, f_new, s.push_force)
        push_off = jp.where(start_push, off_new, s.push_off)
        push_left = jp.where(start_push, steps_new, push_left)
        gap = jp.where(s.push_mode == 2, jax.random.randint(kp2, (), C.PUSH_GAP_BURST[0], C.PUSH_GAP_BURST[1] + 1),
                       jax.random.randint(kp2, (), C.PUSH_GAP_SINGLE[0], C.PUSH_GAP_SINGLE[1] + 1))
        countdown = jp.where(start_push, gap + steps_new, countdown)
        since_push = jp.where((push_left > 0) | push_on, 0, s.since_push + 1)

        # ---------------- next state ----------------
        hist = jp.concatenate([s.hist[1:], frame[None, :]], axis=0)
        wxy = dx.xpos[self.wheel_body_ids, 0:2]
        mu_eff = self._mu_under(s.friction, s.patch, wxy[:, 0], wxy[:, 1])
        s_next = s._replace(
            dx=dx, key=k_next, cmd=cmd_next, cmd_tgt=tgt_next, cmd_rate=rate_next, mode=mode_next, seg_len=seg_next,
            prev_act=a, prev_prev_act=s.prev_act, prev3_act=s.prev_prev_act, hist=hist, step=new_step, cmd_steps=cmd_steps_next,
            mu_eff=mu_eff, push_countdown=countdown, push_left=push_left, push_force=push_force, push_off=push_off,
            since_push=since_push, err_acc=err_acc, ref_yaw=ref_yaw_next, ref_xy=ref_xy_next, sat_run=sat_run, prev_dq=dq, age=s.age + 1,
            step_phase=phase_next, step_gate=gate_next,
            prev_contact=contact_now, st_cnt=st_new, prev_wz=wheel_z, prev_vz=dx.qvel[2], sub_c=sub_c, sub_run=sub_run,
        )
        _, terminal_critic, _ = self._observe(s_next, k_noise, wheel_z, wground, scan)
        metrics["terminal_critic_obs"] = terminal_critic
        s_reset, _, _, _ = self._reset_one(mx, k_reset, lvl_next, False)
        s_out = jax.tree_util.tree_map(lambda r_, n_: jp.where(done, r_, n_), s_reset, s_next)
        s_out = s_out._replace(key=k_next)

        wg_o = jp.where(done, jp.zeros(4), wground)
        scan_o = jp.where(done, jp.zeros_like(scan), scan)
        wz_o = jp.where(done, self.d0.xpos[self.wheel_body_ids, 2], wheel_z)
        obs, critic_obs, aux = self._observe(s_out, k_noise, wz_o, wg_o, scan_o)
        return s_out, obs, critic_obs, aux, reward, terminated, truncated, metrics
