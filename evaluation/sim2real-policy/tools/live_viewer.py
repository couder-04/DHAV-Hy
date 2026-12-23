#!/usr/bin/env python3
"""Live MuJoCo viewer with keyboard control for every model in models/.

    python tools/live_viewer.py                      # opens r10k_it399; press N / B to switch to the next / previous model
    python tools/live_viewer.py --model c4_r0 --env stress_obstacle
    python tools/live_viewer.py --headless --seconds 20 --script "3:0,0,0;6:0.5,0,0"   # no window: prints telemetry

Same simulation the official evaluation suite (envsuite) scores: same robot model, motor limits, observation history
and fall rule. Keys are listed in KEY_HELP. Command limits default to vx 6 m/s / vy 1 m/s / yaw 1.5 rad/s, so the
sticks reach past the speeds these policies were trained for (the policies were trained for commands up to ~3.5 m/s,
so commands above that may make the robot fall: that is expected). Override with --vx-max/--vy-max/--wz-max.

The stick-fraction / telemetry / simulation code is adapted from the `xfarm teleop` tool (MIT, energy-dust contributors).
Needs the envsuite package on PYTHONPATH (see README, `bash tools/setup_envsuite.sh`).
"""
from __future__ import annotations

import argparse, math, os, sys, time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("DHAV_ASSETS_DIR", str(ROOT / "xterra_loco/mjlab/assets/dhav1w"))
sys.path.insert(0, str(ROOT / "environments"))
MODELS = ["r10k_it399", "r10j_it499", "c4_r0", "r10e_it499", "d1_r0", "r10b_it400"]

STEP = 0.1
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262
KEY_COMMA, KEY_PERIOD, KEY_END, KEY_HOME, KEY_DELETE = 44, 46, 269, 268, 261
KEY_N, KEY_B, KEY_SPACE = ord("N"), ord("B"), 32
KEY_HELP = """keys (click the viewer window first):
  Up / Down      forward speed  +/- 10% of the vx limit      (Down below 0 = reverse)
  Left / Right   yaw rate       +/- 10% of the yaw limit     (Left = counter-clockwise)
  , / .          sideways       +/- 10% of the vy limit      (, = left)
  End / Delete / Space   stop (all commands to 0)
  Home           reset the robot to the start pose
  N / B          switch to the next / previous model"""


@dataclass
class Command:
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    reset: bool = False
    switch: int = 0

    def clip(self):
        self.vx, self.vy, self.wz = (float(np.clip(v, -1.0, 1.0)) for v in (self.vx, self.vy, self.wz))
        return self

    def frac(self):
        return np.array([self.vx, self.vy, self.wz], dtype=np.float64)


def apply_key(cmd: Command, key: int, step: float = STEP) -> Command:
    if key == KEY_UP: cmd.vx += step
    elif key == KEY_DOWN: cmd.vx -= step
    elif key == KEY_LEFT: cmd.wz += step
    elif key == KEY_RIGHT: cmd.wz -= step
    elif key == KEY_COMMA: cmd.vy += step
    elif key == KEY_PERIOD: cmd.vy -= step
    elif key in (KEY_END, KEY_DELETE, KEY_SPACE): cmd.vx = cmd.vy = cmd.wz = 0.0
    elif key == KEY_HOME: cmd.reset = True
    elif key == KEY_N: cmd.switch = 1
    elif key == KEY_B: cmd.switch = -1
    cmd.vx, cmd.vy, cmd.wz = (round(v, 3) for v in (cmd.vx, cmd.vy, cmd.wz))
    return cmd.clip()


def parse_script(text):
    out = []
    for part in (p.strip() for p in text.split(";")):
        if not part: continue
        dur, _, vals = part.partition(":")
        v = [float(x) for x in vals.split(",")] if vals else []
        v += [0.0] * (3 - len(v))
        out.append((float(dur), Command(*v[:3]).clip()))
    return out


@dataclass
class Telemetry:
    t: float = 0.0; vx: float = 0.0; vy: float = 0.0; wz: float = 0.0; height: float = 0.0
    roll_deg: float = 0.0; pitch_deg: float = 0.0; x: float = 0.0; fell: str | None = None
    cmd: list = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def line(self):
        c = self.cmd
        return (f"t={self.t:6.2f}s cmd=({c[0]:+.2f},{c[1]:+.2f},{c[2]:+.2f}) vx={self.vx:+.2f} vy={self.vy:+.2f} wz={self.wz:+.2f} "
                f"x={self.x:6.1f}m h={self.height:.2f}m roll={self.roll_deg:+.0f} pitch={self.pitch_deg:+.0f}" + (f"  FELL ({self.fell})" if self.fell else ""))


class Sim:
    """One robot on one envsuite terrain, stepped at the policy rate."""

    def __init__(self, policy, env_id, vx_max, vy_max, wz_max):
        from envsuite.render import ensure_gl_backend
        ensure_gl_backend()
        import mujoco
        from envsuite.config import load_config
        from envsuite.contract import WHEEL_MASK, DCMotor, ObsBuilder
        from envsuite.policy import load_policy
        from envsuite.run import effective_contract
        from envsuite.scenarios import get_env
        from envsuite.sim import MIN_BASE_HEIGHT, TILT_LIMIT_DEG, Robot, apply_hw_limits, build_model
        from envsuite.suites import get_profile, resolve_command_limits
        self.mj, self.wheel = mujoco, WHEEL_MASK
        self.tilt, self.min_h = math.radians(TILT_LIMIT_DEG), MIN_BASE_HEIGHT
        scfg = load_config(None)
        self.profile = get_profile(None)
        self.env = get_env(env_id)
        self.policy = load_policy(str(policy), deploy=str(Path(policy).with_name("deploy.yaml")))
        dep = getattr(self.policy.contract, "deploy_raw", None)
        self.limits = resolve_command_limits(dep, scfg.commands, {"vx_max": vx_max, "vy_max": vy_max, "wz_max": wz_max},
                                             deploy_source=str(self.policy.contract.source), config_source="config.yaml")
        contract, self.history_init = effective_contract(self.policy.contract, self.profile, scfg.history_init)
        self.c = c = apply_hw_limits(contract, self.profile)
        self.m = build_model(scfg, self.env, None, offscreen=(1280, 720), profile=self.profile, joint_names=c.joint_names)
        self.d = mujoco.MjData(self.m)
        self.rb = Robot(self.m, c)
        self.motor = DCMotor(c.effort_limit, c.saturation_effort, c.velocity_limit)
        self.obs = ObsBuilder(c)
        self.pos_mask = np.array([k == "position" for k in c.kind])
        self.a2j = np.array([c.joint_names.index(n) for n in c.action_joint_order])
        self.decim = max(1, round(c.policy_dt / self.m.opt.timestep))
        self.dt = self.decim * self.m.opt.timestep
        self.reset()

    def reset(self):
        mj, m, d, c, rb = self.mj, self.m, self.d, self.c, self.rb
        mj.mj_resetData(m, d)
        z0 = self.env.terrain.height_at(0.0, 0.0)
        d.qpos[rb.free_q:rb.free_q + 3] = [0.0, 0.0, z0 + c.init_pos_z]
        d.qpos[rb.free_q + 3:rb.free_q + 7] = [1, 0, 0, 0]
        d.qpos[rb.qadr] = c.default_joint_pos
        mj.mj_forward(m, d)
        if hasattr(self.policy, "reset"): self.policy.reset(seed=0)
        self.obs.reset()
        self.last_action = np.zeros(len(c.joint_names))
        self.targets = np.where(self.pos_mask, c.default_joint_pos, 0.0)

    def step(self, frac):
        mj, m, d, c, rb = self.mj, self.m, self.d, self.c, self.rb
        cmd = np.clip(np.asarray(frac, dtype=np.float64), -1.0, 1.0) * self.limits.scale()
        R = d.xmat[rb.base_id].reshape(3, 3)
        q_rel = d.qpos[rb.qadr].copy() - c.default_joint_pos
        q_rel[self.wheel] = 0.0
        o = self.obs.push(cmd, R.T @ d.cvel[rb.base_id][:3], R.T @ np.array([0.0, 0.0, -1.0]), q_rel, d.qvel[rb.dadr].copy(), self.last_action, np.zeros(3))
        a = np.asarray(self.policy.act(o), dtype=np.float64).reshape(-1)
        if c.raw_action_clip is not None: a = np.clip(a, -c.raw_action_clip, c.raw_action_clip)
        self.last_action = a.copy()
        a_j = np.empty_like(a); a_j[self.a2j] = a
        raw = np.where(self.pos_mask, c.default_joint_pos + a_j * c.action_scale, a_j * c.action_scale)
        self.targets = np.clip(raw, c.target_lo, c.target_hi)
        for _ in range(self.decim):
            qq, vv = d.qpos[rb.qadr], d.qvel[rb.dadr]
            tau = np.where(self.pos_mask, c.stiffness * (self.targets - qq) - c.damping * vv, c.damping * (self.targets - vv))
            ctrl = self.motor.clip(tau, vv) / rb.gear
            d.ctrl[rb.act] = np.where(rb.ctrl_limited, np.clip(ctrl, rb.mjcf_ctrl_lo, rb.mjcf_ctrl_hi), ctrl)
            mj.mj_step(m, d)
        return self.telemetry(cmd)

    def telemetry(self, cmd):
        d, rb = self.d, self.rb
        R = d.xmat[rb.base_id].reshape(3, 3); cv = d.cvel[rb.base_id]
        off = d.subtree_com[rb.base_id] - d.xpos[rb.base_id]
        lin_b = R.T @ (cv[3:6] - np.cross(cv[0:3], off))
        roll = math.atan2(R[2, 1], R[2, 2]); pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
        pos = d.xpos[rb.base_id]; h = float(pos[2] - self.env.terrain.height_at(pos[0], pos[1]))
        fell = "sim_unstable" if not np.all(np.isfinite(d.qpos)) else "tilt" if (abs(roll) > self.tilt or abs(pitch) > self.tilt) else "base_height" if h < self.min_h else None
        return Telemetry(t=float(d.time), vx=float(lin_b[0]), vy=float(lin_b[1]), wz=float((R.T @ cv[0:3])[2]), height=h,
                         roll_deg=math.degrees(roll), pitch_deg=math.degrees(pitch), x=float(pos[0]), fell=fell, cmd=[float(v) for v in cmd])


def model_path(name):
    p = ROOT / "models" / name / "final.pt"
    if not p.exists(): sys.exit(f"unknown model {name!r}; available: {', '.join(MODELS)}")
    return p


def run_viewer(a, idx):
    import mujoco, mujoco.viewer
    while True:
        name = MODELS[idx]
        sim = Sim(model_path(name), a.env, a.vx_max, a.vy_max, a.wz_max)
        lim = sim.limits
        print(f"\n[viewer] model {name} | env {a.env} | {1 / sim.dt:.0f} Hz | full stick = vx {lim.vx_max:g} m/s, vy {lim.vy_max:g} m/s, yaw {lim.wz_max:g} rad/s")
        print(KEY_HELP)
        cmd = Command()
        with mujoco.viewer.launch_passive(sim.m, sim.d, key_callback=lambda k: apply_key(cmd, k)) as v:
            v.cam.trackbodyid = sim.rb.base_id; v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING; v.cam.distance = 3.0
            t0, sim_t0, last = time.perf_counter(), sim.d.time, 0.0
            while v.is_running() and not cmd.switch:
                if cmd.reset:
                    cmd.reset = False; sim.reset(); t0, sim_t0 = time.perf_counter(), sim.d.time
                with v.lock(): tel = sim.step(cmd.frac())
                if tel.fell:
                    print(f"\n[viewer] fell ({tel.fell}); resetting"); sim.reset(); t0, sim_t0 = time.perf_counter(), sim.d.time
                v.sync()
                if time.perf_counter() - last > 0.4:
                    print(f"\r[{name}] " + tel.line() + " " * 6, end="", flush=True); last = time.perf_counter()
                lag = (sim.d.time - sim_t0) - (time.perf_counter() - t0)
                if lag > 0: time.sleep(lag)
        if not cmd.switch: return
        idx = (idx + cmd.switch) % len(MODELS)


def run_headless(a, name):
    sim = Sim(model_path(name), a.env, a.vx_max, a.vy_max, a.wz_max)
    steps = parse_script(a.script); t_end = a.seconds or sum(s for s, _ in steps)
    t, k, seg_end, nxt, falls, vmax = 0.0, 0, steps[0][0], 0.0, 0, 0.0
    while t < t_end - 1e-9:
        while t >= seg_end and k < len(steps) - 1: k += 1; seg_end += steps[k][0]
        tel = sim.step(steps[k][1].frac()); vmax = max(vmax, tel.vx)
        if tel.t >= nxt or tel.fell: print(f"[{name}] " + tel.line(), flush=True); nxt += 2.0
        if tel.fell: falls += 1; sim.reset(); nxt = 0.0
        t += sim.dt
    print(f"[{name}] done: {t:.0f}s simulated, falls {falls}, peak forward speed {vmax:.2f} m/s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODELS[0], choices=MODELS); ap.add_argument("--env", default="terrain_sweep_flat", help="envsuite scenario / terrain (python -m envsuite list)")
    ap.add_argument("--vx-max", type=float, default=6.0); ap.add_argument("--vy-max", type=float, default=1.0); ap.add_argument("--wz-max", type=float, default=1.5)
    ap.add_argument("--headless", action="store_true"); ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--script", default="2:0,0,0;4:0.25,0,0;4:0.5,0,0;3:0.25,0,0.5;3:0,0.6,0;2:0,0,0", help="headless drive: seconds:vx,vy,yaw (stick fractions);...")
    ap.add_argument("--all", action="store_true", help="headless: run the script on every model")
    a = ap.parse_args()
    if a.headless or not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or sys.platform in ("darwin", "win32")):
        os.environ.setdefault("MUJOCO_GL", "egl")
        for n in (MODELS if a.all else [a.model]): run_headless(a, n)
    else:
        run_viewer(a, MODELS.index(a.model))


if __name__ == "__main__":
    main()
