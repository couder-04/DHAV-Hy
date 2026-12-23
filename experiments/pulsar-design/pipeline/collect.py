"""Phase 1 of Stage 2: make the data in MuJoCo, on the Worlds standard (needs MuJoCo + driver policies).

For each episode: draw a feasible world (worlds.py), build its terrain, change the robot and motors, then
drive it with one driver policy through the organisers' rollout (eval_policy_dhav1w.rollout, unchanged).
A wrapper sits between the rollout and the driver, as in E13, and every 20 ms it:
  1. applies what changes during an episode: commands, grip patches, pushes, air drag, stickiness, probes
  2. builds the frame the robot would really see: sensor errors, delays, drops; cmd = the raw stick command,
     last_action = the action SENT (E13's blind delay cue fixed, trap 1)
  3. records that frame, the clean frame, the sent action and every true value in targets.py
  4. passes the action on with smoothing, wheel gain and the command delay

Runs only where simulation is allowed (Kaggle / PARAM), never on the laptop. A smoke run needs the user's OK.

usage: python collect.py --scripts <organisers' scripts copy> --drivers <dir>[,<dir>...] --out <dir>
                         --episodes N --workers W [--seed 0] [--duration 12] [--cmd-mode independent]
                         [--hold uniform] [--probe-share 0] [--nominal-share 0.2]
"""
import argparse
import json
import os
import signal
import sys
import time
import types
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import worlds as W        # noqa: E402
import targets as TG      # noqa: E402

TERRAIN_GROUP = 4         # robot collision geoms are group 3 (dhav1w.xml); terrain gets its own group
MAX_SPHERES = 4000        # cap on bump geoms; the bump field shrinks to keep it (spacing_used is saved)
ARENA_BYTES = 512 << 20   # MuJoCo arena per model (stack + contacts)
FIELD_X, FIELD_Y = (-10.0, 100.0), (-6.0, 6.0)
DROP_EDGE_X = 3.0
FALL_TILT, FALL_HEIGHT = 1.0, 0.12
STICK_GAP_M = 0.02                  # sticky soil lets go of a wheel 2 cm above the ground (ASSUMED)
SLIP_FLAG, STEP_FLAG = 0.3, 0.5


# ----------------------------------------------------------------------------- terrain
def _rot(w):
    """Terrain rotation: pitch (uphill along +x is positive) then roll (left side higher is positive)."""
    th, ps = np.radians(w["slope_deg"]), np.radians(w["side_deg"])
    ry = np.array([[np.cos(-th), 0, np.sin(-th)], [0, 1, 0], [-np.sin(-th), 0, np.cos(-th)]])
    rx = np.array([[1, 0, 0], [0, np.cos(ps), -np.sin(ps)], [0, np.sin(ps), np.cos(ps)]])
    return ry @ rx


def _quat(R):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q


def terrain_xml(w, surf, rng):
    """All terrain shapes in one tilted body: plane, bumps (half-buried spheres), turf, obstacles, stairs, drop deck."""
    g = f'contype="1" conaffinity="1" group="{TERRAIN_GROUP}"'
    geoms = [f'<geom name="floor" type="plane" size="0 0 0.05" material="groundplane" {g}/>']
    deck = 0.0
    if w["drop_on"] > 0.5:
        deck = w["drop_m"]
        geoms.append(f'<geom name="t_deck" type="box" size="4 3 {deck / 2:.4f}" pos="{DROP_EDGE_X - 4:.3f} 0 {deck / 2:.4f}" '
                     f'material="stair" {g}/>')
    x_free = DROP_EDGE_X if deck > 0 else 0.0
    area = (FIELD_X[1] - FIELD_X[0]) * (FIELD_Y[1] - FIELD_Y[0])
    used = {}
    k = 0
    for name, height, spacing, radius in (("bump", w["bump_m"], w["bump_spacing_m"], 0.28),
                                          ("turf", surf["turf_m"], 0.25, 0.10)):
        if height <= 1e-4:
            continue
        spacing = max(spacing, np.sqrt(area / MAX_SPHERES))
        used[name] = spacing
        for x in np.arange(FIELD_X[0], FIELD_X[1], spacing):
            for y in np.arange(FIELD_Y[0], FIELD_Y[1], spacing):
                px, py = x + rng.uniform(-0.35, 0.35) * spacing, y + rng.uniform(-0.35, 0.35) * spacing
                if px * px + py * py < 0.8 ** 2 or (deck > 0 and px < x_free):
                    continue
                h, r = rng.uniform(0.35, 1.0) * height, radius * rng.uniform(0.8, 1.4)
                geoms.append(f'<geom name="t_{name}{k}" type="sphere" size="{r:.3f}" pos="{px:.3f} {py:.3f} {h - r:.4f}" '
                             f'material="stair" {g}/>')
                k += 1
    for i in range(int(w["obstacle_count"])):
        if w["obstacle_m"] <= 1e-4:
            break
        curb = rng.random() < 0.3
        sx, sy = rng.uniform(0.25, 0.5), (FIELD_Y[1] if curb else rng.uniform(0.25, 0.5))
        px, py = rng.uniform(x_free + 3, 80), (0.0 if curb else rng.uniform(-3, 3))
        hz = w["obstacle_m"] / 2
        geoms.append(f'<geom name="t_obst{i}" type="box" size="{sx:.3f} {sy:.3f} {hz:.4f}" pos="{px:.3f} {py:.3f} {hz:.4f}" '
                     f'material="stair" {g}/>')
    # smooth rolling ground: shallow caps of large spheres (wheel-friendly, no heightfield facets)
    if w["smooth_noise_m"] > 1e-4:
        L = w["smooth_len_m"]
        n = 0
        for x in np.arange(FIELD_X[0], FIELD_X[1], L):
            for y in np.arange(FIELD_Y[0], FIELD_Y[1], L):
                px, py = x + rng.uniform(-0.3, 0.3) * L, y + rng.uniform(-0.3, 0.3) * L
                if (px * px + py * py < 1.0) or (deck > 0 and px < x_free) or n >= MAX_SPHERES // 4:
                    continue
                h = rng.uniform(0.3, 1.0) * w["smooth_noise_m"]
                R = W.cap_radius(L, h)
                geoms.append(f'<geom name="t_smooth{n}" type="sphere" size="{R:.3f}" pos="{px:.3f} {py:.3f} {h - R:.4f}" '
                             f'material="stair" {g}/>')
                n += 1
        used["smooth"] = L
    # waves: long shallow crests across the path (capsules along y)
    if w["wave_m"] > 1e-4 and w["wave_count"] > 0:
        L = w["wave_len_m"]
        R = W.cap_radius(L, w["wave_m"])
        for i in range(int(w["wave_count"])):
            px = x_free + 4.0 + i * 2.0 * L
            geoms.append(f'<geom name="t_wave{i}" type="capsule" size="{R:.3f}" '
                         f'fromto="{px:.3f} {FIELD_Y[0]:.2f} {w["wave_m"] - R:.4f} {px:.3f} {FIELD_Y[1]:.2f} {w["wave_m"] - R:.4f}" '
                         f'material="stair" {g}/>')
    x0, top = x_free + 2.0, 0.0
    n_steps = int(w["step_count"]) if w["step_m"] > 1e-3 else 0
    for i in range(n_steps):
        top += w["step_m"] * (1 + rng.uniform(-1, 1) * w["step_random"])
        length = w["step_tread_m"] if i < n_steps - 1 else 6.0
        geoms.append(f'<geom name="t_step{i}" type="box" size="{length / 2:.3f} {FIELD_Y[1]:.2f} {top / 2:.4f}" '
                     f'pos="{x0 + length / 2:.3f} 0 {top / 2:.4f}" material="stair" {g}/>')
        x0 += w["step_tread_m"]
    q = _quat(_rot(w))
    body = (f'    <body name="terrain" quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}">\n      '
            + "\n      ".join(geoms) + "\n    </body>\n")
    return body, deck, used


def scene_xml(scenebuild, w, surf, rng, name):
    body, deck, used = terrain_xml(w, surf, rng)
    xml = (scenebuild._scene_header(name, "dhav1w") + "  <worldbody>\n" + scenebuild._SCENE_LIGHT + body
           + "  </worldbody>\n</mujoco>\n")
    return xml, deck, used


def compile_model(mujoco, path, w):
    """Compile, then mount the payload as a rigid child of the base at (x, y, z) (negative = lighter base)."""
    kg = w["payload_kg"]
    spec = mujoco.MjSpec.from_file(str(path))
    try:
        spec.memory = ARENA_BYTES          # many terrain contacts overflow MuJoCo's default arena (119327)
    except AttributeError:
        pass
    if kg > 0:
        body = spec.body("base").add_body(name="s2_payload", pos=[w["payload_x"], w["payload_y"], w["payload_z"]])
        geom = body.add_geom(name="s2_payload_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.03],
                             contype=0, conaffinity=0)
        geom.mass = float(kg)
    model = spec.compile()
    if kg < 0:
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        model.body_mass[base] = max(1.0, model.body_mass[base] + kg)
    return model


def apply_model(mujoco, model, w, surf, wheel_geoms):
    """Robot and ground changes that hold for the whole episode."""
    terrain = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    payload = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "s2_payload")
    robot_bodies = [b for b in range(1, model.nbody)
                    if b not in (terrain, payload) and model.body_rootid[b] != terrain]
    for b in robot_bodies:
        model.body_mass[b] *= w["link_mass"]
        model.body_inertia[b] *= w["link_mass"]
    for g in wheel_geoms:                                   # wheels have contact priority: their values win
        model.geom_friction[g, 0] = surf["mu"]
        model.geom_friction[g, 2] = surf["c_r"] * W.R_WHEEL
        model.geom_size[g, 0] *= (1 + w["wheel_radius"])
        if surf["sink_m"] > 0:                              # APPROX: static penetration ~ g (d_max T zeta)^2
            model.geom_solref[g, 0] = np.clip(np.sqrt(surf["sink_m"] / W.G) / 0.95, 0.002, 0.2)
        else:
            model.geom_solref[g, 0] = w["softness_s"]
    return robot_bodies


def apply_joints(model, idx, w):
    for i in range(16):
        d = idx.dof_idx[i]
        model.dof_damping[d] *= w["damping"]
        model.dof_armature[d] *= w["armature"]
        if i not in TG_WHEEL_COLS:
            model.dof_frictionloss[d] = w["joint_friction"] * (2.0 if i in TG_KNEE_COLS else 1.0)


TG_KNEE_COLS, TG_WHEEL_COLS = [2, 6, 10, 14], [3, 7, 11, 15]


def timing_on(w, delays_always=False):
    """errors_on gates the whole of list 4/4 (timing and sensing); off = nominal values.
    delays_always (23 Nov): the three delays stay as drawn whatever errors_on says; errors_on gates the rest."""
    keys = ["cmd_delay_ms", "obs_delay_ms", "jitter_ms", "drop_p", "loop_rate", "smoothing", "gyro_bias",
            "grav_bias", "joint_zero", "play", "flex"]
    if delays_always:
        keys = [k for k in keys if k not in W.DELAYS]
    out = dict(w)
    if w["errors_on"] < 0.5:
        for k in keys:
            out[k] = W.PARAMS[W.INDEX[k]].nominal
        out["grav_lag_s"], out["rounding"] = 0.0, 0.0
    return out


# ----------------------------------------------------------------------------- the robot's view
class Sensors:
    """List 4/4 on the frame: biases, drift, lag, joint zeros, rounding, play, flex, per-step noise."""

    def __init__(self, w, rng, period):
        self.on, self.rng, self.p = w["errors_on"] > 0.5, rng, period
        self.gyro_b = rng.uniform(-1, 1, 3) * w["gyro_bias"]
        self.walk = np.zeros(3)
        self.grav_b = rng.uniform(-1, 1, 3) * w["grav_bias"]
        self.grav_lag = w["grav_lag_s"]
        self.zero = rng.uniform(-1, 1, 16) * w["joint_zero"]
        self.zero[TG_WHEEL_COLS] = 0.0
        self.round, self.play, self.flex = w["rounding"], w["play"], w["flex"]
        self.g_lp, self.q_read = None, None

    def __call__(self, f, tau):
        if not self.on:
            return f.copy()
        r, g = self.rng, f.copy()
        self.walk += r.normal(0, 0.0005, 3)
        g[3:6] += 0.25 * (self.gyro_b + self.walk + r.uniform(-0.2, 0.2, 3))
        grav = f[6:9] + self.grav_b + r.uniform(-0.05, 0.05, 3)
        k = 1.0 if self.grav_lag <= 0 else min(1.0, self.p / self.grav_lag)
        self.g_lp = grav if self.g_lp is None else self.g_lp + k * (grav - self.g_lp)
        g[6:9] = self.g_lp / (np.linalg.norm(self.g_lp) + 1e-9)
        q = f[9:25] + self.zero + self.flex * tau + r.uniform(-0.01, 0.01, 16)
        if self.q_read is None:
            self.q_read = q.copy()
        moved = np.abs(q - self.q_read) > self.play          # play: the reading sticks inside a dead band
        self.q_read = np.where(moved, q, self.q_read)
        qr = self.q_read if self.round <= 0 else np.round(self.q_read / self.round) * self.round
        g[9:25] = qr
        g[9 + np.array(TG_WHEEL_COLS)] = f[9 + np.array(TG_WHEEL_COLS)]   # wheel angles stay zeroed
        g[25:41] += 0.05 * r.uniform(-0.5, 0.5, 16)
        return g


class Delays:
    """Obs delay (whole frames), frame drop, and command delay with jitter (legs; wheels half) as a blend."""

    def __init__(self, w, rng, period):
        self.rng, self.p = rng, period
        self.obs_k = int(round(w["obs_delay_ms"] / 1000 / period))
        self.drop = w["drop_p"]
        self.leg_ms, self.wheel_ms, self.jit_ms = w["cmd_delay_ms"], w["cmd_delay_ms"] / 2, w["jitter_ms"]
        self.alpha, self.gain = w["smoothing"], w["wheel_gain"]
        self.frames, self.acts, self.given, self.smooth = [], deque(maxlen=64), None, None

    def frame(self, f):
        self.frames.append(f)
        out = self.frames[max(0, len(self.frames) - 1 - self.obs_k)]
        if self.given is not None and self.rng.random() < self.drop:
            out = self.given                                 # dropped: the old frame again
        self.given = out
        return out

    def action(self, a_sent):
        a = a_sent.copy()
        self.smooth = a if self.smooth is None else self.alpha * self.smooth + (1 - self.alpha) * a
        a = self.smooth.copy()
        a[TG_WHEEL_COLS] *= self.gain
        self.acts.append(a)
        out = a.copy()
        jit = self.rng.uniform(0, self.jit_ms)
        for cols, ms in ((slice(None), self.leg_ms), (TG_WHEEL_COLS, self.wheel_ms)):
            ticks = (ms + jit) / 1000 / self.p
            k, f = int(np.floor(ticks)), ticks - np.floor(ticks)
            new = self.acts[max(0, len(self.acts) - 1 - k)]
            old = self.acts[max(0, len(self.acts) - 2 - k)]
            out[cols] = ((1 - f) * new + f * old)[cols]       # APPROX: the sub-tick part as a blend
        return out

    @property
    def cmd_ms(self):
        return self.leg_ms + self.jit_ms / 2


# ----------------------------------------------------------------------------- policy layout (as in E13)
def _blocks(rt, H):
    widths = [3, 3, 3, 16, 16, 16] + ([3] if rt.has_pose_cmd else [])
    o, res = 0, []
    for k in widths:
        res.append((o, k))
        o += H * k
    return res


def newest(vec, rt, H, n1, term_major):
    if term_major:
        return np.concatenate([vec[o:o + H * k].reshape(H, k)[-1] for o, k in _blocks(rt, H)])
    return vec[:n1].copy()


def rebuild(hist, rt, H, term_major):
    """History (oldest first, frames of the policy's width) -> the policy's input vector."""
    if not term_major:
        return hist[::-1].reshape(-1)
    out, s = [], 0
    for _, k in _blocks(rt, H):
        out.append(hist[:, s:s + k].reshape(-1))
        s += k
    return np.concatenate(out)


# ----------------------------------------------------------------------------- measured leg actuators
# Organisers' measured hip/thigh curve (23 Nov, design/sources/organiser_leg_torque_speed_2026-11-23.md), joint side:
#   tau(w) = min(38.71, 53.34 - 0.9759 w - 0.04997 w^2), 0 <= w <= 24.33 rad/s; knee: torque x 2, speed / 2.
LEG_PLATEAU = 38.71
HIP_THIGH, KNEE = [0, 1, 4, 5, 8, 9, 12, 13], [2, 6, 10, 14]


def leg_curve(w):
    """Motoring torque limit (N m) of a hip/thigh joint at speed w >= 0 (rad/s), measured; 0 past 24.33 rad/s."""
    w = np.asarray(w, dtype=np.float64)
    return np.clip(np.minimum(LEG_PLATEAU, 53.34 - 0.9759 * w - 0.04997 * w * w), 0.0, None)


def measured_limits(dq, kt, s):
    """(lo, hi) for the 12 leg joints in policy order, as arrays over HIP_THIGH + KNEE.

    kt scales torque, s = V * sag / kt scales speed (ASSUMED: the plateau is a current limit, so torque ~ kt; the
    droop is back-EMF, so speed ~ V / kt, as in the linear model). Motoring quadrants follow the curve; braking
    quadrants keep the plateau (no braking data yet; the organisers say mirror the curve for now, which only says
    the negative-speed motoring side is the same shape)."""
    dq = np.asarray(dq, dtype=np.float64)
    lo, hi = np.empty(16), np.empty(16)
    for cols, t_mul, w_mul in ((HIP_THIGH, 1.0, 1.0), (KNEE, 2.0, 0.5)):
        w = dq[cols] / (w_mul * s[cols])
        plateau = t_mul * kt[cols] * LEG_PLATEAU
        drive_fwd = t_mul * kt[cols] * leg_curve(np.maximum(w, 0.0))
        drive_rev = t_mul * kt[cols] * leg_curve(np.maximum(-w, 0.0))
        hi[cols] = np.where(w >= 0, drive_fwd, plateau)
        lo[cols] = np.where(w <= 0, -drive_rev, -plateau)
    return lo, hi


def install_measured_legs(act, keep):
    """Replace act.limits on this actuator instance: legs from the measured curve, wheels from the existing model.
    Reads the live scaling every call (kt from effort, V * sag / kt from v_nl), so battery sag keeps working."""
    original = act.limits                                    # the class method bound to this instance

    def limits(dq):
        lo, hi = original(dq)                                # wheels (and legs, overwritten below)
        legs = HIP_THIGH + KNEE
        kt = np.ones(16)
        kt[legs] = act.effort[legs] / keep["eff"][legs]
        s = np.ones(16)
        s[legs] = act.v_nl[legs] / keep["vnl"][legs]
        mlo, mhi = measured_limits(dq, kt, s)
        lo[legs], hi[legs] = mlo[legs], mhi[legs]
        return lo, hi
    act.limits = limits


# ----------------------------------------------------------------------------- one episode
def run_episode(ctx, eid, w, duration, cmd_mode, hold):
    import mujoco
    import torch
    ev, drv, scenebuild = ctx["ev"], ctx["drv"], ctx["scenebuild"]
    rt, net = ctx["rts"][int(w["driver"])], ctx["nets"][int(w["driver"])]
    lo_d, hi_d = ctx["ranges"][int(w["driver"])]                 # the driver's own trained command range
    if hasattr(net, "reset"):                                     # stateful drivers (dark submission) between episodes
        net.reset()
    rng = np.random.default_rng(int(w["seed"]))
    w = timing_on(w, ctx.get("delays_always", False))
    surf = W.surface(w)
    tag = run_tag()
    xml, deck, used = scene_xml(scenebuild, w, surf, rng, f"s2_{ctx['wid']:03d}")
    # unique per job, task and worker: parallel jobs share the stack's xmls folder (PARAM /scratch, garuda home)
    path = scenebuild.write_scene(xml, f"scene_s2_{tag}_w{ctx['wid']:03d}.xml")
    model = compile_model(mujoco, path, w)
    wheel_geoms = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in drv.FOOT_GEOM_NAMES]
    apply_model(mujoco, model, w, surf, wheel_geoms)
    data = mujoco.MjData(model)
    idx = ev.index_model(model)
    apply_joints(model, idx, w)
    mujoco.mj_setConst(model, data)                         # derived masses/inertia after the changes (audit 24 Nov)
    terrain_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "terrain")
    terrain_geoms = set(int(g) for g in np.flatnonzero(model.geom_bodyid == terrain_body))
    robot_geoms = set(int(g) for g in range(model.ngeom) if g not in terrain_geoms and model.geom_contype[g])
    leg_geoms = robot_geoms - set(wheel_geoms)
    wjid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, drv.POLICY_JOINT_NAMES[i]) for i in TG_WHEEL_COLS]
    wbody = [int(model.jnt_bodyid[j]) for j in wjid]
    R_ter = _rot(w)
    n_ter = R_ter[:, 2]
    m_tot = float(mujoco.mj_getTotalmass(model))

    # runtime changes, restored at the end
    keep = dict(kp=rt.kp.copy(), kd=rt.kd.copy(), eff=rt.actuator.effort.copy(), sat=rt.actuator.sat.copy(),
                vnl=rt.actuator.v_nl.copy(), dt=rt.policy_dt)

    def restore():                                          # also called by worker() when an episode fails or times out
        rt.policy = net
        rt.kp, rt.kd, rt.policy_dt = keep["kp"], keep["kd"], keep["dt"]
        rt.actuator.effort, rt.actuator.sat, rt.actuator.v_nl = keep["eff"], keep["sat"], keep["vnl"]
        rt.actuator.__dict__.pop("limits", None)            # back to the class method
    ctx["restore"] = restore
    rt.kp, rt.kd = keep["kp"] * w["kp"], keep["kd"] * w["kd"]
    rt.actuator.effort = keep["eff"] * w["kt"]
    rt.actuator.sat = keep["sat"] * w["kt"] * w["voltage"]
    rt.actuator.v_nl = keep["vnl"] * w["voltage"] / w["kt"]
    rt.policy_dt = drv.POLICY_DT * (1 + w["loop_rate"])
    period = rt.policy_dt
    if ctx.get("actuator", "sim") == "measured":            # organisers' measured leg curve (23 Nov); wheels unchanged
        install_measured_legs(rt.actuator, keep)

    def nominal_limits(dq):
        cur = (rt.actuator.effort, rt.actuator.sat, rt.actuator.v_nl)
        rt.actuator.effort, rt.actuator.sat, rt.actuator.v_nl = keep["eff"], keep["sat"], keep["vnl"]
        lo, hi = rt.actuator.limits(dq)
        rt.actuator.effort, rt.actuator.sat, rt.actuator.v_nl = cur
        return lo, hi

    H, n1 = rt.num_obs_history // rt.num_one_step_obs, rt.num_one_step_obs
    term_major = rt.history_layout == drv.LAYOUT_TERM_MAJOR
    sensors, delays = Sensors(w, rng, period), Delays(w, rng, period)
    sched = W.command_schedule(w, duration, rng, mode=cmd_mode, hold=hold, driver_range=(lo_d, hi_d))
    if ctx.get("fixed_cmd"):                                # fall test: one command for the whole episode
        sched = sched[:1]
    if ctx.get("raw"):                                      # fall test: the driver straight on the rollout, no wrapper
        rt.policy = net
        u_raw = np.clip(sched[0][2], lo_d, hi_d).astype(np.float32)   # same clip as the wrapper gives the driver
        sched = [(0.0, sched[0][1], u_raw)]
        try:
            ev.rollout(model, data, rt, idx, u_raw, duration, spawn_dz=deck)
        finally:
            restore()
        rot = drv._rot_from_quat(data.xquat[idx.base_id])
        tilt = float(np.arccos(np.clip(rot[2, 2], -1, 1)))
        return {"episode": eid, "raw": True, "end_tilt_rad": tilt, "fell": tilt > FALL_TILT,
                "end_x_m": float(data.xpos[idx.base_id][0]), "cmd": sched[0][2].tolist(), "period_s": period}
    if w["start"] == 0 and not ctx.get("fixed_cmd"):        # standing: hold still for the first second
        sched = [(0.0, np.zeros(3), np.zeros(3))] + [(max(1.0, t0), c, u) for t0, c, u in sched]

    def term(name, v):                                      # the evaluator's per-term clip (deploy.yaml)
        clip = rt.term_clips.get(name)
        return np.clip(v, clip[0], clip[1]) if clip is not None else v
    pushes = [(rng.uniform(1.0, duration - 1.0), w["push_dv"], rng.uniform(0, 2 * np.pi))
              for _ in range(int(w["push_count"]))]
    if w["start"] == 3:
        pushes.append((0.1, rng.uniform(0, 2.2), rng.uniform(0, 2 * np.pi)))
    patch_sign = rng.choice([-1.0, 1.0], max(1, int(w["patch_count"])))
    t_probe = rng.uniform(2.0, max(2.5, duration - 4.0)) if w["probe_on"] > 0.5 else None

    st = dict(step=0, odo=0.0, a_prev=np.zeros(16, np.float32), hist=None, grip_lp=0.0, grip_bound=0.0,
              motor_bound=0.0, first_slip=None, t_drop=-9.0, edge_side=None, mu=surf["mu"], t_tilt=None, t_low=None)
    rec = ctx["rec"]

    def command(t):
        c, u = sched[0][1], sched[0][2]
        for t0, ci, ui in sched:
            if t0 <= t:
                c, u = ci, ui
        if t_probe is not None and t_probe <= t < t_probe + 3.0:
            return np.zeros(3), np.zeros(3)
        return c, u

    down, ray_gid = np.array([0.0, 0.0, -1.0]), np.zeros(1, np.int32)
    ter_mask = np.zeros(6, np.uint8)
    ter_mask[TERRAIN_GROUP] = 1

    def world_forces(t, v_w):
        """Pushes, air drag and stickiness, as body forces for the next tick."""
        data.xfrc_applied[:] = 0.0
        on = False
        for t0, dv, ang in pushes:
            if t0 <= t < t0 + 0.1:
                f = m_tot * dv / 0.1
                data.xfrc_applied[idx.base_id, :3] += f * np.array([np.cos(ang), np.sin(ang), 0.0])
                on = True
        if w["start"] == 2 and t < 0.1:                     # tilted start: a roll impulse
            data.xfrc_applied[idx.base_id, 3] += 40.0
        speed = np.linalg.norm(v_w)
        data.xfrc_applied[idx.base_id, :3] += -0.5 * 1.225 * w["air_cda"] * speed * v_w
        if surf["stick_n"] > 0:                             # sticky soil (24 Nov, user): cohesion holds the wheel down
            for b, g in zip(wbody, wheel_geoms):            # APPROX: F_adh = c A at contact, linear to 0 at STICK_GAP_M
                dist = mujoco.mj_ray(model, data, data.xpos[b].astype(np.float64), down, ter_mask, 1, b, ray_gid)
                gap = dist - model.geom_size[g, 0] if dist >= 0 else np.inf
                if gap < STICK_GAP_M:
                    data.xfrc_applied[b, 2] -= surf["stick_n"] * (1.0 - max(gap, 0.0) / STICK_GAP_M)
        return on, any(t0 <= t < t0 + 0.6 for t0, _, _ in pushes)

    def truths(t, a_sent, push_recent):
        d = data
        rot = drv._rot_from_quat(d.xquat[idx.base_id])
        v = drv.root_link_lin_vel_b(d, idx.base_id, rot)
        vel6 = np.zeros(6)
        mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, idx.base_id, vel6, 0)
        v_w = vel6[3:].copy()
        gid = np.zeros(1, np.int32)
        mask = np.zeros(6, np.uint8)
        mask[TERRAIN_GROUP] = 1
        dist = mujoco.mj_ray(model, d, d.xpos[idx.base_id].astype(np.float64), np.array([0.0, 0.0, -1.0]), mask, 1, -1, gid)
        height = float(dist) if dist >= 0 else np.nan
        touch, used_mu, sink, leg_hit = np.zeros(4), np.zeros(4), [], 0.0
        f6 = np.zeros(6)
        for k in range(d.ncon):
            c = d.contact[k]
            pair = (int(c.geom1), int(c.geom2))
            ter = pair[0] in terrain_geoms or pair[1] in terrain_geoms
            if not ter:
                continue
            other = pair[1] if pair[0] in terrain_geoms else pair[0]
            if other in wheel_geoms:
                j = wheel_geoms.index(other)
                touch[j] = 1.0
                mujoco.mj_contactForce(model, d, k, f6)
                if abs(f6[0]) > 5.0:
                    used_mu[j] = max(used_mu[j], float(np.hypot(f6[1], f6[2]) / abs(f6[0])))
                sink.append(max(0.0, -float(c.dist)))
            elif other in leg_geoms:
                leg_hit = 1.0
        slip = []
        for i, j, b in zip(TG_WHEEL_COLS, wjid, wbody):
            mujoco.mj_objectVelocity(model, d, mujoco.mjtObj.mjOBJ_BODY, b, vel6, 0)
            fwd = np.cross(d.xaxis[j], n_ter)                 # rolling direction on the ground plane (audit: was world up)
            fwd /= np.linalg.norm(fwd) + 1e-9
            slip.append(d.qvel[idx.dof_idx[i]] * model.geom_size[wheel_geoms[0], 0] - float(vel6[3:] @ fwd))
        slip = np.array(slip)
        dq = np.array([d.qvel[idx.dof_idx[i]] for i in range(16)])
        tau = np.array([d.actuator_force[idx.act_idx[i]] for i in range(16)])
        lo, hi = rt.actuator.limits(dq)
        lim = np.where(tau >= 0, hi, -lo)
        # a limit near zero (past the no-load speed) gives no usable ratio: NaN, not 1e6 (audit 24 Nov)
        use = np.where(lim > 1e-3, np.abs(tau) / np.maximum(lim, 1e-3), np.where(np.abs(tau) > 1e-3, np.nan, 0.0))
        over = (lim <= 1e-3) & (np.abs(tau) > 1e-3)          # pushing against a ~zero limit: saturated, no headroom
        sat_now = float(np.any(use > 0.98) or over.any())
        nlo, nhi = nominal_limits(dq)
        nlim = np.where(tau >= 0, nhi, -nlo)
        ok = nlim > 1.0
        if ok.any():
            st["motor_bound"] = max(st["motor_bound"], float(np.max(np.abs(tau[ok]) / nlim[ok])))
        st["grip_lp"] = 0.9 * st["grip_lp"] + 0.1 * float(used_mu.max())
        st["grip_bound"] = max(st["grip_bound"], st["grip_lp"])
        heading = rot[:, 0].copy()
        heading[2] = 0.0
        heading /= np.linalg.norm(heading) + 1e-9
        left = np.cross([0.0, 0.0, 1.0], heading)
        mujoco.mj_subtreeVel(model, d)                         # whole-robot CoM velocity (world), not filled by default
        v_com = d.subtree_linvel[idx.base_id].copy()
        slope = np.degrees(np.arctan(-(n_ter @ heading) / n_ter[2]))
        side = np.degrees(np.arctan(-(n_ter @ left) / n_ter[2]))
        tilt = float(np.arccos(np.clip(rot[2, 2], -1, 1)))
        if st["t_tilt"] is None and tilt > FALL_TILT:
            st["t_tilt"] = t
        if st["t_low"] is None and height == height and height < FALL_HEIGHT:
            st["t_low"] = t
        x_ter = float(R_ter.T @ d.xpos[idx.base_id] @ np.array([1.0, 0.0, 0.0]))
        if deck > 0:
            side_now = x_ter > DROP_EDGE_X
            if st["edge_side"] is False and side_now:
                st["t_drop"] = t
            st["edge_side"] = side_now
        slip_flag = (np.abs(slip) > SLIP_FLAG) & (touch > 0)
        if slip_flag.any() and st["first_slip"] is None:
            st["first_slip"] = t
        speed = float(np.linalg.norm(v_w))
        row = {
            "vx": v[0], "vy": v[1], "vz": v[2], "height": height,
            "vx_com": float(v_com @ heading), "vy_com": float(v_com @ left),
            **{f"contact_{n}": touch[i] for i, n in enumerate(TG.WHEELS)},
            **{f"slip_{n}": slip[i] for i, n in enumerate(TG.WHEELS)},
            **{f"slip_flag_{n}": float(slip_flag[i]) for i, n in enumerate(TG.WHEELS)},
            "grip": st["mu"], "payload": w["payload_kg"], "payload_z": w["payload_z"] if w["payload_kg"] > 0 else 0.0,
            "slope": slope, "side_slope": side, "motor": w["kt"] * w["voltage"], "rolling": surf["c_r"],
            "sinkage": float(np.mean(sink)) if sink else 0.0, "stickiness": surf["stick_n"], "air_drag": w["air_cda"],
            "resistance": surf["c_r"] + 0.5 * 1.225 * w["air_cda"] * speed ** 2 / (m_tot * W.G),
            "cmd_delay_ms": delays.cmd_ms, "obs_delay_ms": 1000 * delays.obs_k * period, "tick_s": period,
            "bus_sag": st.get("sag", 1.0), "battery_r": w["battery_r"],
            "push_recent": float(push_recent), "drop_recent": float(t - st["t_drop"] < 1.0),
            "saturated": sat_now,
            **{f"use_{n}": use[i] for i, n in enumerate(TG.JOINTS)},
            **{f"mu_used_{n}": used_mu[i] for i, n in enumerate(TG.WHEELS)},
            "grip_bound": st["grip_bound"], "motor_bound": st["motor_bound"],
            "grip_margin": st["mu"] - float(used_mu.max()), "torque_headroom": 0.0 if over.any() else (float(np.nanmin(1 - use)) if np.isfinite(use).any() else np.nan),
            "fall": float(tilt > FALL_TILT or (height == height and height < FALL_HEIGHT)), "leg_hit": leg_hit,
            "probe_active": float(t_probe is not None and t_probe <= t < t_probe + 3.0),
            "event_slip": float(slip_flag.any()), "event_saturation": sat_now,
            "event_action_step": float(np.max(np.abs(a_sent - st["a_prev"])) > STEP_FLAG),
        }
        return np.array([row[n] for n in TG.NAMES], np.float32), v_w, tau, x_ter

    def call(x, fn):
        t = st["step"] * period
        f_clean = newest(x.numpy().reshape(-1), rt, H, n1, term_major)
        if f_clean.shape[0] == 57:
            f_clean = np.concatenate([f_clean, np.zeros(3, np.float32)])
        c, u = command(t)
        f_clean[0:3] = term("velocity_commands", c)              # raw stick command
        f_clean[41:57] = term("last_action", st["a_prev"])       # last action SENT (trap 1 fixed)
        tau = np.array([data.actuator_force[idx.act_idx[i]] for i in range(16)])
        f_seen = delays.frame(sensors(f_clean, tau)).copy()   # copy: the delay buffer keeps its own frames
        f_seen[0:3], f_seen[41:57] = f_clean[0:3], f_clean[41:57]   # controller-side terms: never delayed (24 Nov audit)
        f_drv = f_seen.copy()
        f_drv[0:3] = term("velocity_commands", np.clip(u, lo_d, hi_d))   # clamped to v_max(w) and the driver's range
        f_drv = f_drv[:n1]
        st["hist"] = np.tile(f_drv, (H, 1)) if st["hist"] is None else np.vstack([st["hist"][1:], f_drv])
        x2 = torch.tensor(rebuild(st["hist"], rt, H, term_major), dtype=x.dtype).reshape(x.shape)
        with torch.no_grad():
            a = fn(x2).squeeze(0).cpu().numpy().astype(np.float32)
        if rt.raw_action_clip is not None:
            a = np.clip(a, -rt.raw_action_clip, rt.raw_action_clip)
        if t_probe is not None and t_probe + 1.0 <= t < t_probe + 2.5:      # M4 push-pull grip probe
            ramp = 6.0 * (t - t_probe - 1.0) / 1.5
            a[[3, 7]], a[[11, 15]] = ramp, -ramp
        if t_probe is not None and t_probe + 2.6 <= t < t_probe + 2.8:      # M4 action step for delay
            a[2] += 0.3
        on, recent = world_forces(t, st.get("v_w", np.zeros(3)))
        # battery sag: the motors get less voltage while they draw current (Aux-PPO drew R but never applied it)
        row, v_w, _, x_ter = truths(t, a, recent)             # before the sag update: tau and its limit pair (audit)
        # battery sag for the next tick
        dq = np.array([data.qvel[idx.dof_idx[i]] for i in range(16)])
        st["sag"] = W.bus_sag(float(np.sum(np.maximum(tau * dq, 0.0))), w["battery_r"], w["voltage"])
        rt.actuator.sat = keep["sat"] * w["kt"] * w["voltage"] * st["sag"]
        rt.actuator.v_nl = keep["vnl"] * w["voltage"] * st["sag"] / w["kt"]
        st["v_w"] = v_w
        st["odo"] += float(np.linalg.norm(v_w[:2])) * period
        if w["patch_count"] > 0:
            p = int(st["odo"] // w["patch_len_m"])
            mu = surf["mu"] * (1 + patch_sign[(p - 1) % len(patch_sign)] * w["patch_depth"]) \
                if 1 <= p <= w["patch_count"] else surf["mu"]
            if mu != st["mu"]:
                for g in wheel_geoms:
                    model.geom_friction[g, 0] = mu
                st["mu"] = mu
        rec["seen"].append(f_seen.astype(np.float32))
        rec["clean"].append(f_clean.astype(np.float32))
        rec["sent"].append(a.copy())
        rec["truth"].append(row)
        rec["t"].append(t)
        rec["epi"].append(eid)
        st["a_prev"] = a.copy()
        st["step"] += 1
        return torch.tensor(delays.action(a)).unsqueeze(0)

    class Wrapped:
        def __call__(self, x):
            return call(x, net)

        def act_inference(self, x):
            return call(x, net.act_inference)

    rt.policy = Wrapped()
    try:
        ev.rollout(model, data, rt, idx, sched[0][2].astype(np.float32), duration, spawn_dz=deck)
    finally:
        restore()
    warn = {n: int(data.warning[getattr(mujoco.mjtWarning, n)].number) for n in ("mjWARN_BADQACC", "mjWARN_BADQVEL",
                                                                                  "mjWARN_BADQPOS", "mjWARN_CNSTRFULL")}
    return {"episode": eid, "seed": int(w["seed"]), "bump_spacing_used": used.get("bump", 0.0),
            "turf_spacing_used": used.get("turf", 0.0), "deck_m": deck, "mass_kg": m_tot, "ticks": st["step"],
            "ticks_expected": int(round(duration / period)), "period_s": period,
            "t_tilt": st["t_tilt"], "t_low_clearance": st["t_low"], "mj_warnings": warn}


# ----------------------------------------------------------------------------- workers
class EpisodeTimeout(Exception):
    pass


def _timeout(signum, frame):
    raise EpisodeTimeout("episode ran past --episode-timeout")


SAVE_EVERY = 8                                      # episodes per part file (24 Nov: was one file per worker at the end)


def _atomic(path, write):
    """Write to a temporary name, then rename: a reader never sees half a file."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def run_tag():
    """Job id for scene file names: SLURM (PARAM), else PBS (garuda: JOB is passed into the container), else the pid."""
    if "SLURM_JOB_ID" in os.environ:
        return f"{os.environ.get('SLURM_ARRAY_JOB_ID', os.environ['SLURM_JOB_ID'])}_{os.environ.get('SLURM_ARRAY_TASK_ID', '0')}"
    job = os.environ.get("JOB") or os.environ.get("PBS_JOBID", "").split(".")[0]
    return f"pbs{job}" if job else f"local{os.getppid()}"


def worker(job):
    wid, jobs, args = job
    sys.path.insert(0, args["scripts"])
    import torch
    import eval_policy_dhav1w as ev
    import sim2sim_mujoco_dhav1w as drv
    import _scene_builder as scenebuild
    torch.set_num_threads(1)
    import yaml
    rts, nets, phys, ranges = [], [], [], []
    for d in args["drivers"]:
        pt = next(f"{d}/{n}" for n in ("final.pt", "policy.pt") if os.path.exists(f"{d}/{n}"))
        rt = ev.build_runtime("s2", pt, f"{d}/deploy.yaml", False,
                              actuator_args=types.SimpleNamespace(actuator_model="p50"))
        rt.spawn_yaw = 0.0
        tw = (yaml.safe_load(open(f"{d}/deploy.yaml")) or {}).get("twist_command", {})
        ranges.append((np.array([tw.get(k, [-9, 9])[0] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")]),
                       np.array([tw.get(k, [-9, 9])[1] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")])))
        rts.append(rt)
        nets.append(rt.policy)
        phys.append(dict(kp_calf=float(rt.kp[2]), kd_calf=float(rt.kd[2]), scale_calf=float(rt.per_joint_scale[2]),
                         kd_wheel=float(rt.kd[3]), scale_wheel=float(rt.per_joint_scale[3]),
                         r_wheel=W.R_WHEEL, wheel_stall=W.WHEEL_STALL, wheel_noload=45.0))
    rec = {k: [] for k in ("seen", "clean", "sent", "truth", "t", "epi")}
    ctx = dict(ev=ev, drv=drv, scenebuild=scenebuild, rts=rts, nets=nets, rec=rec, wid=wid, ranges=ranges,
               raw=args.get("raw", False), fixed_cmd=args.get("fixed_cmd", False),
               delays_always=args.get("delays_always", False), actuator=args.get("actuator", "sim"))
    meta, chunk = [], 0
    signal.signal(signal.SIGALRM, _timeout)

    def save():                                     # every SAVE_EVERY episodes: a killed job keeps what it finished
        nonlocal meta, chunk
        if not meta:
            return
        stem = Path(args["out"]) / f"part_{wid:03d}_{chunk:03d}"
        info = {"episodes": meta, "phys": phys, "driver_ranges": [[a.tolist(), b.tolist()] for a, b in ranges]}
        _atomic(stem.with_suffix(".json"), lambda f: f.write(json.dumps(info, indent=1).encode()))
        if rec["t"]:                                # json first, then the npz: a loaded npz always has its json
            arr = dict(seen=np.array(rec["seen"], np.float32), clean=np.array(rec["clean"], np.float32),
                       sent=np.array(rec["sent"], np.float32), truth=np.array(rec["truth"], np.float32),
                       t=np.array(rec["t"], np.float32), epi=np.array(rec["epi"], np.int64))
            _atomic(stem.with_suffix(".npz"), lambda f: np.savez_compressed(f, **arr))
        for k in rec:
            rec[k].clear()
        meta, chunk = [], chunk + 1

    for eid, w in jobs:
        n0 = len(rec["t"])
        ctx["restore"] = None
        t0 = time.monotonic()
        try:
            signal.alarm(int(args["episode_timeout"]))      # a hung episode is dropped, not the whole job
            meta.append(run_episode(ctx, eid, w, args["duration"], args["cmd_mode"], args["hold"]))
        except Exception as e:                      # one bad world must not kill the worker: drop that episode
            for k in rec:
                del rec[k][n0:]
            if ctx["restore"]:                      # runtime gains, actuator scales, policy, measured curve
                ctx["restore"]()
            for r in rts:                           # never leave a measured-curve wrapper on for the next episode
                r.actuator.__dict__.pop("limits", None)
            meta.append({"episode": eid, "error": f"{type(e).__name__}: {str(e)[:200]}"})
            print(f"episode {eid} dropped after {time.monotonic() - t0:.0f} s: {type(e).__name__}: {str(e)[:120]}",
                  flush=True)
        finally:
            signal.alarm(0)
        if len(meta) >= SAVE_EVERY:
            save()
    save()
    return wid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts", required=True)
    ap.add_argument("--drivers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--cmd-mode", default="independent",
                    choices=["independent", "conditional", "uniform", "driver"])   # independent decided 23 Nov; A/B in test
    ap.add_argument("--hold", default="exponential", choices=["uniform", "exponential"])   # decided 23 Nov
    ap.add_argument("--probe-share", type=float, default=0.0)
    ap.add_argument("--nominal-share", type=float, default=0.2)
    ap.add_argument("--soil-share", type=float, default=0.5)
    ap.add_argument("--errors-share", type=float, default=0.5)
    ap.add_argument("--drop-share", type=float, default=0.5)
    ap.add_argument("--fixed-cmd", action="store_true", help="fall test: one command for the whole episode")
    ap.add_argument("--episode-timeout", type=float, default=900.0,
                    help="seconds of wall clock per episode before it is dropped (24 Nov: one hung worker held a job 1 h)")
    ap.add_argument("--raw", action="store_true", help="fall test: driver straight on the rollout, no wrapper, no recording")
    ap.add_argument("--budget", type=int, default=0, help="difficulty budget K (0 = old draw; DECIDED 23 Nov: 16)")
    ap.add_argument("--delays-always", action="store_true", help="delays always drawn, not gated by errors_on (23 Nov)")
    ap.add_argument("--actuator", default="sim", choices=["sim", "measured"],
                    help="leg torque limits: the simulator's linear model, or the organisers' measured curve (23 Nov)")
    a = ap.parse_args()
    drivers = a.drivers.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    worlds, report = W.draw(a.episodes, seed=a.seed, nominal_share=a.nominal_share, n_drivers=len(drivers),
                            probe_share=a.probe_share, soil_share=a.soil_share, errors_share=a.errors_share,
                            drop_share=a.drop_share, budget=a.budget, delays_always=a.delays_always)
    mat, names = W.to_matrix(worlds)
    np.savez_compressed(out / "worlds.npz", worlds=mat, names=np.array(names))
    json.dump({"report": report, "args": vars(a), "truth_names": TG.NAMES, "drivers": drivers},
              open(out / "collect.json", "w"), indent=1)
    import plots
    plots.worlds(mat, names, report, out / "figures")
    print(json.dumps(report), flush=True)
    args = dict(scripts=a.scripts, drivers=drivers, out=str(out), duration=a.duration, cmd_mode=a.cmd_mode, hold=a.hold,
                raw=a.raw, fixed_cmd=a.fixed_cmd, episode_timeout=a.episode_timeout, delays_always=a.delays_always, actuator=a.actuator)
    jobs = [(i, [(e, worlds[e]) for e in range(i, a.episodes, a.workers)], args) for i in range(a.workers)]
    # a worker killed from outside (OOM, signal) raises BrokenProcessPool here instead of hanging the job (audit)
    failed = 0
    with ProcessPoolExecutor(a.workers, mp_context=get_context("fork")) as pool:
        futs = [pool.submit(worker, j) for j in jobs]
        for f in as_completed(futs):
            try:
                print("worker done", f.result(), flush=True)
            except Exception as e:
                failed += 1
                print(f"worker FAILED: {type(e).__name__}: {str(e)[:200]} (its saved parts are kept)", flush=True)
    if failed:
        print(f"{failed} worker(s) FAILED: the saved parts are valid but the run is incomplete", flush=True)
    if not a.raw:                                           # raw: nothing recorded, the fall-test table is in part_*.json
        import dataset as DS
        plots.data(DS.load([str(out)]), out / "figures")
    if failed:
        sys.exit(3)


if __name__ == "__main__":
    main()
