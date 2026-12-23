"""``xfarm teleop <policy>``: drive a trained policy by hand in MuJoCo.

Commands are RC-style stick fractions in -1..1 (forward vx 0..1 at full
stick, vy and yaw both ways), scaled by the policy's command limits exactly
as the suite does: explicit flags > ``deploy.yaml`` ``commands:`` >
envsuite ``config.yaml`` ``commands:`` > suite default (5.0 m/s in suite v1.2.1,
3.0 m/s in v1.1/v1.2; 0.5 m/s, 1.0 rad/s). The simulation is the evaluation one (same model, hardware
limits, DC-motor clip, observation history and reset rule), so what you
feel here is what the suite scores.

Input:
* keyboard in the MuJoCo viewer window (see ``KEY_HELP``);
* a gamepad via ``pygame`` when installed (``pip install 'xfarm[teleop]'``):
  left stick = vx / vy, right stick X = yaw, button A/0 = stop, B/1 = reset
  (``XFARM_PAD_YAW_AXIS`` picks the yaw axis if your pad maps it elsewhere).

Without a display (SSH, CI, a headless GPU box) it falls back to a scripted
drive that prints telemetry and can record ``--video``. On macOS the viewer
needs ``mjpython`` (shipped with mujoco); teleop re-launches itself under it.
"""

from __future__ import annotations

import math
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import osutil

STEP = 0.1          # stick fraction per key press
DEADZONE = 0.08     # gamepad axis dead zone
DEFAULT_SCRIPT = "2:0,0,0;4:0.3,0,0;4:0.6,0,0;3:0.3,0,0.5;3:0,0.6,0;3:0,0,0"

# GLFW key codes (what mujoco.viewer passes to key_callback)
KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT = 265, 264, 263, 262
KEY_COMMA, KEY_PERIOD, KEY_END, KEY_HOME, KEY_DELETE = 44, 46, 269, 268, 261

KEY_HELP = """keys (in the viewer window):
  Up / Down      forward speed  +/- 10% of vx_max
  Left / Right   yaw rate       +/- 10% of wz_max (left = counter-clockwise)
  , / .          sideways       +/- 10% of vy_max (, = left)
  End / Delete   stop (all commands to 0)
  Home           reset the robot to the start pose
gamepad: left stick vx/vy, right stick X yaw, button 0 stop, button 1 reset"""


@dataclass
class Command:
    """Stick fractions; ``scaled(limits)`` gives (vx m/s, vy m/s, yaw rad/s)."""

    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    reset: bool = False

    def clip(self) -> Command:
        self.vx, self.vy, self.wz = (float(np.clip(v, -1.0, 1.0)) for v in (self.vx, self.vy, self.wz))
        return self

    def frac(self) -> np.ndarray:
        return np.array([self.vx, self.vy, self.wz], dtype=np.float64)

    def scaled(self, limits) -> np.ndarray:
        return self.frac() * np.asarray(limits, dtype=np.float64)


def apply_key(cmd: Command, key: int, step: float = STEP) -> Command:
    """Update ``cmd`` for one key press (pure; unit-tested)."""
    if key == KEY_UP:
        cmd.vx += step
    elif key == KEY_DOWN:
        cmd.vx -= step
    elif key == KEY_LEFT:
        cmd.wz += step
    elif key == KEY_RIGHT:
        cmd.wz -= step
    elif key == KEY_COMMA:
        cmd.vy += step
    elif key == KEY_PERIOD:
        cmd.vy -= step
    elif key in (KEY_END, KEY_DELETE):
        cmd.vx = cmd.vy = cmd.wz = 0.0
    elif key == KEY_HOME:
        cmd.reset = True
    cmd.vx, cmd.vy, cmd.wz = (round(v, 3) for v in (cmd.vx, cmd.vy, cmd.wz))
    return cmd.clip()


def pad_yaw_axis() -> int:
    """Right-stick X axis index: SDL joystick order differs per OS (Linux evdev puts the
    left trigger at 2, Windows/macOS put RX there). Override with XFARM_PAD_YAW_AXIS."""
    env = os.environ.get("XFARM_PAD_YAW_AXIS")
    if env and env.strip().isdigit():
        return int(env)
    return 3 if sys.platform.startswith("linux") else 2


def axes_to_command(axes: list[float], deadzone: float = DEADZONE,
                    yaw_axis: int | None = None) -> Command | None:
    """Gamepad axes -> fractions (0 LX, 1 LY, ``yaw_axis`` RX). None when centred."""
    def dz(v):
        return 0.0 if abs(v) < deadzone else float(v)
    if len(axes) < 2:
        return None
    lx, ly = dz(axes[0]), dz(axes[1])
    ya = pad_yaw_axis() if yaw_axis is None else int(yaw_axis)
    rx = dz(axes[ya]) if len(axes) > ya else 0.0
    if lx == ly == rx == 0.0:
        return None
    return Command(vx=-ly, vy=-lx, wz=-rx).clip()


def parse_script(text: str) -> list[tuple[float, Command]]:
    """``"2:0,0,0;5:0.5,0,0"`` -> [(seconds, Command)]; fractions vx,vy,yaw."""
    out = []
    for part in (p.strip() for p in text.split(";")):
        if not part:
            continue
        dur, _, vals = part.partition(":")
        v = [float(x) for x in vals.split(",")] if vals else []
        v += [0.0] * (3 - len(v))
        if float(dur) <= 0 or len(v) != 3:
            raise ValueError(f"bad script step {part!r}; use seconds:vx,vy,yaw (fractions)")
        out.append((float(dur), Command(*v[:3]).clip()))
    if not out:
        raise ValueError("empty script")
    return out


def display_available() -> bool:
    if sys.platform in ("darwin", "win32"):
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


class Gamepad:
    """Optional pygame joystick; silently absent when pygame or a pad is missing."""

    def __init__(self):
        self.js = None
        try:
            os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
            import pygame
            pygame.init()
            pygame.joystick.init()
            if pygame.joystick.get_count() > 0:
                self.pg = pygame
                self.js = pygame.joystick.Joystick(0)
                self.js.init()
                print(f"[teleop] gamepad: {self.js.get_name()}")
        except Exception:  # noqa: BLE001 - pygame missing or no SDL backend
            self.js = None

    def poll(self, cmd: Command) -> Command:
        if self.js is None:
            return cmd
        self.pg.event.pump()
        if self.js.get_numbuttons() > 1 and self.js.get_button(1):
            cmd.reset = True
        if self.js.get_numbuttons() > 0 and self.js.get_button(0):
            cmd.vx = cmd.vy = cmd.wz = 0.0
            return cmd
        pad = axes_to_command([self.js.get_axis(i) for i in range(self.js.get_numaxes())])
        if pad is not None:
            cmd.vx, cmd.vy, cmd.wz = pad.vx, pad.vy, pad.wz
        return cmd


@dataclass
class Telemetry:
    t: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    height: float = 0.0
    roll_deg: float = 0.0
    pitch_deg: float = 0.0
    x: float = 0.0
    fell: str | None = None
    cmd: list = field(default_factory=lambda: [0.0, 0.0, 0.0])

    def line(self) -> str:
        c = self.cmd
        return (f"t={self.t:6.2f}s cmd=({c[0]:+.2f},{c[1]:+.2f},{c[2]:+.2f}) "
                f"vx={self.vx:+.2f} vy={self.vy:+.2f} wz={self.wz:+.2f} x={self.x:6.1f}m "
                f"h={self.height:.2f}m roll={self.roll_deg:+.0f} pitch={self.pitch_deg:+.0f}"
                + (f"  FELL ({self.fell})" if self.fell else ""))


class TeleopSim:
    """One robot on one envsuite terrain, stepped at the policy rate."""

    def __init__(self, policy, env_id: str = "flat_tracking", *, suite: str | None = None,
                 deploy: str | None = None, assets_dir: str | None = None,
                 history_init: str | None = None, vx_max=None, vy_max=None, wz_max=None,
                 offscreen=(1280, 720)):
        from envsuite.render import ensure_gl_backend
        ensure_gl_backend()
        import mujoco
        from envsuite.config import load_config
        from envsuite.contract import WHEEL_MASK, DCMotor, ObsBuilder
        from envsuite.policy import find_deploy_yaml, load_policy
        from envsuite.run import effective_contract
        from envsuite.scenarios import get_env
        from envsuite.sim import (
            MIN_BASE_HEIGHT,
            TILT_LIMIT_DEG,
            Robot,
            apply_hw_limits,
            build_model,
        )
        from envsuite.suites import get_profile, resolve_command_limits

        self.mj, self.wheel = mujoco, WHEEL_MASK
        self.tilt, self.min_h = math.radians(TILT_LIMIT_DEG), MIN_BASE_HEIGHT
        scfg = load_config(assets_dir)
        self.profile = get_profile(suite)
        self.env = get_env(env_id)
        if Path(str(policy)).is_dir():          # run folder / policy folder -> policy.pt (+ its deploy.yaml)
            from .checks import locate
            from .evaluate import find_policy
            loc = locate(Path(str(policy)))
            deploy = deploy or (str(loc["deploy"]) if loc["deploy"] else None)
            policy = str(loc["policy"] or find_policy(Path(str(policy))))
        self.policy = load_policy(policy, deploy=deploy)
        dep, dsrc = getattr(self.policy.contract, "deploy_raw", None), str(self.policy.contract.source)
        if dep is None and Path(str(policy)).is_file():
            dy = find_deploy_yaml(Path(str(policy)))
            if dy is not None:
                import yaml
                dep, dsrc = yaml.safe_load(dy.read_text(encoding="utf-8")) or {}, str(dy)
        self.limits = resolve_command_limits(dep, scfg.commands,
                                             {"vx_max": vx_max, "vy_max": vy_max, "wz_max": wz_max},
                                             deploy_source=dsrc,
                                             config_source=str(scfg.config_path or "config.yaml"))
        contract, self.history_init = effective_contract(self.policy.contract, self.profile,
                                                         history_init or scfg.history_init)
        self.c = c = apply_hw_limits(contract, self.profile)
        self.m = build_model(scfg, self.env, None, offscreen=offscreen, profile=self.profile,
                             joint_names=c.joint_names)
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
        if hasattr(self.policy, "reset"):
            self.policy.reset(seed=0)
        self.obs.reset()
        self.last_action = np.zeros(len(c.joint_names))
        self.targets = np.where(self.pos_mask, c.default_joint_pos, 0.0)

    def step(self, frac: np.ndarray) -> Telemetry:
        """One policy step (``decim`` physics steps) with stick fractions ``frac``."""
        mj, m, d, c, rb = self.mj, self.m, self.d, self.c, self.rb
        cmd = np.clip(np.asarray(frac, dtype=np.float64), -1.0, 1.0) * self.limits.scale()
        R = d.xmat[rb.base_id].reshape(3, 3)
        q = d.qpos[rb.qadr].copy()
        q_rel = q - c.default_joint_pos
        q_rel[self.wheel] = 0.0
        o = self.obs.push(cmd, R.T @ d.cvel[rb.base_id][:3], R.T @ np.array([0.0, 0.0, -1.0]),
                          q_rel, d.qvel[rb.dadr].copy(), self.last_action, np.zeros(3))
        a = np.asarray(self.policy.act(o), dtype=np.float64).reshape(-1)
        if c.raw_action_clip is not None:
            a = np.clip(a, -c.raw_action_clip, c.raw_action_clip)
        self.last_action = a.copy()
        a_j = np.empty_like(a)
        a_j[self.a2j] = a
        raw = np.where(self.pos_mask, c.default_joint_pos + a_j * c.action_scale, a_j * c.action_scale)
        self.targets = np.clip(raw, c.target_lo, c.target_hi)
        for _ in range(self.decim):
            qq, vv = d.qpos[rb.qadr], d.qvel[rb.dadr]
            tau = np.where(self.pos_mask, c.stiffness * (self.targets - qq) - c.damping * vv,
                           c.damping * (self.targets - vv))
            ctrl = self.motor.clip(tau, vv) / rb.gear
            d.ctrl[rb.act] = np.where(rb.ctrl_limited, np.clip(ctrl, rb.mjcf_ctrl_lo, rb.mjcf_ctrl_hi), ctrl)
            mj.mj_step(m, d)
        return self.telemetry(cmd)

    def telemetry(self, cmd) -> Telemetry:
        d, rb = self.d, self.rb
        R = d.xmat[rb.base_id].reshape(3, 3)
        cv = d.cvel[rb.base_id]
        off = d.subtree_com[rb.base_id] - d.xpos[rb.base_id]
        lin_b = R.T @ (cv[3:6] - np.cross(cv[0:3], off))
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = -math.asin(max(-1.0, min(1.0, R[2, 0])))
        pos = d.xpos[rb.base_id]
        h = float(pos[2] - self.env.terrain.height_at(pos[0], pos[1]))
        fell = None
        if not np.all(np.isfinite(d.qpos)):
            fell = "sim_unstable"
        elif abs(roll) > self.tilt or abs(pitch) > self.tilt:
            fell = "tilt"
        elif h < self.min_h:
            fell = "base_height"
        return Telemetry(t=float(d.time), vx=float(lin_b[0]), vy=float(lin_b[1]), wz=float((R.T @ cv[0:3])[2]),
                         height=h, roll_deg=math.degrees(roll), pitch_deg=math.degrees(pitch),
                         x=float(pos[0]), fell=fell, cmd=[float(v) for v in cmd])

    def banner(self) -> str:
        lim = self.limits
        return (f"[teleop] env {self.env.id} | suite {self.profile.version} | {1 / self.dt:.0f} Hz | "
                f"history init {self.history_init}\n[teleop] full stick = vx {lim.vx_max:g} m/s, "
                f"vy {lim.vy_max:g} m/s, yaw {lim.wz_max:g} rad/s ({lim.source})")


def run_headless(sim: TeleopSim, script: str = DEFAULT_SCRIPT, video: str | None = None,
                 seconds: float | None = None, print_every: float = 1.0) -> list[Telemetry]:
    steps = parse_script(script)
    writer = None
    if video:
        from envsuite.render import VideoWriter, probe_rendering
        ok, msg = probe_rendering()
        if ok:
            Path(video).parent.mkdir(parents=True, exist_ok=True)
            writer = VideoWriter(Path(video), 1024, 576, 25)
        else:
            print(f"[teleop] no offscreen rendering ({msg}); continuing without video")
    log, t_end, next_print = [], seconds or sum(s for s, _ in steps), 0.0
    try:
        t, k, seg_end = 0.0, 0, steps[0][0]
        n = 0
        while t < t_end - 1e-9:
            while t >= seg_end and k < len(steps) - 1:
                k += 1
                seg_end += steps[k][0]
            tel = sim.step(steps[k][1].frac())
            log.append(tel)
            if writer is not None:
                writer.maybe_frame(sim.m, sim.d, sim.rb.base_id, n, sim.dt, hud="teleop " + tel.line()[:60])
            if tel.t >= next_print or tel.fell:
                print("[teleop] " + tel.line(), flush=True)
                next_print += print_every
            if tel.fell:
                sim.reset()
                next_print = 0.0
            t += sim.dt
            n += 1
    finally:
        if writer is not None:
            writer.close()
            print(f"[teleop] video -> {video}")
    return log


def _maybe_mjpython() -> None:
    """macOS: launch_passive needs mjpython; re-exec once if it is available."""
    if sys.platform != "darwin" or os.environ.get("XFARM_TELEOP_REEXEC"):
        return
    exe = shutil.which("mjpython") or str(Path(sys.executable).with_name("mjpython"))
    if Path(exe).is_file():
        os.environ["XFARM_TELEOP_REEXEC"] = "1"
        os.execv(exe, [exe, "-m", "xfarm", *sys.argv[1:]])


def run_viewer(sim: TeleopSim, seconds: float | None = None) -> None:
    import mujoco.viewer
    cmd, pad = Command(), Gamepad()

    def on_key(key):
        apply_key(cmd, key)

    print(KEY_HELP)
    with mujoco.viewer.launch_passive(sim.m, sim.d, key_callback=on_key) as v:
        v.cam.trackbodyid = sim.rb.base_id
        v.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        v.cam.distance = 3.0
        t0, last_print = time.perf_counter(), 0.0
        sim_t0 = sim.d.time
        while v.is_running() and (seconds is None or sim.d.time < seconds):
            pad.poll(cmd)
            if cmd.reset:
                cmd.reset = False
                sim.reset()
                t0, sim_t0 = time.perf_counter(), sim.d.time
            with v.lock():
                tel = sim.step(cmd.frac())
            if tel.fell:
                print(f"[teleop] fell ({tel.fell}); resetting")
                sim.reset()
                t0, sim_t0 = time.perf_counter(), sim.d.time
            v.sync()
            if time.perf_counter() - last_print > 0.5:
                print("\r[teleop] " + tel.line() + " " * 8, end="", flush=True)
                last_print = time.perf_counter()
            lag = (sim.d.time - sim_t0) - (time.perf_counter() - t0)
            if lag > 0:
                time.sleep(lag)
    print()


def teleop(policy: str, env_id: str = "flat_tracking", *, headless: bool = False,
           script: str | None = None, video: str | None = None, seconds: float | None = None,
           **sim_kw) -> int:
    viewer = not headless and display_available()
    if viewer:
        _maybe_mjpython()
    if not viewer:
        os.environ.setdefault("MUJOCO_GL", osutil.gl_backends()[0])  # egl on Linux, glfw on macOS/Windows
    sim = TeleopSim(policy, env_id, **sim_kw)
    print(sim.banner())
    if viewer:
        try:
            run_viewer(sim, seconds)
            return 0
        except Exception as e:  # noqa: BLE001 - no GL context, mjpython missing, ...
            print(f"[teleop] viewer unavailable ({type(e).__name__}: {e}); falling back to a scripted drive")
            if sys.platform == "darwin":
                print("[teleop] on macOS run it with `mjpython -m xfarm teleop ...` for the viewer")
            sim.reset()
    else:
        print("[teleop] no display: scripted drive (use --script 'sec:vx,vy,yaw;...', fractions)")
    log = run_headless(sim, script or DEFAULT_SCRIPT, video=video, seconds=seconds)
    falls = sum(1 for t in log if t.fell)
    print(f"[teleop] done: {len(log)} steps, {log[-1].t if log else 0:.1f}s sim, falls {falls}")
    return 0
