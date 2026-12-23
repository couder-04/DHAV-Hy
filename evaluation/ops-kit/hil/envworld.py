"""The robot's world for hardware-in-the-loop, from sim2real-bench (envsuite): environments, terrain, command
schedules, pushes, payloads, motor law and termination rules, stepped ONE physics step at a time so body.py can run
it in real time and apply whatever targets the Pi has sent.

The physics per step is envsuite.sim.run_trial's substep (PD on legs, velocity PD on wheels, DC-motor torque cap,
hardware limits, actuator gear and ctrl range, pushes, mid-run payload attach) and check() applies run_trial's
termination rules. Left out on purpose: run_trial's simulated command / observation delays (here the delays are
real) and the suite's own sensor noise (sensors.py adds noise).

Scenario keys: a built-in sim2real-bench scenario (flat_cruise, ripples, curbs, push), an environment id of the
suite (terrain_sweep_flat, stress_push, dash_standing, ...) or env_id:trial_name.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

XT = Path(__file__).resolve().parents[2]
SIM2REAL = XT / "sim2real-bench"
ASSETS = XT / "dark" / "xterra_loco" / "mjlab" / "assets" / "dhav1w"
HERE = Path(__file__).resolve().parent
# Prefer the checkout's envsuite over any installed copy (must be first on sys.path).
sys.path.insert(0, str(SIM2REAL))
if str(HERE) not in sys.path:
    sys.path.insert(1, str(HERE))
import importlib
import envsuite  # noqa: E402
if not Path(envsuite.__file__).resolve().is_relative_to(SIM2REAL.resolve()):
    # Another import already bound the installed package — reload from the checkout.
    for k in [k for k in sys.modules if k == "envsuite" or k.startswith("envsuite.")]:
        del sys.modules[k]
    envsuite = importlib.import_module("envsuite")
if not Path(envsuite.__file__).resolve().is_relative_to(SIM2REAL.resolve()):
    raise ImportError(f"envsuite was imported from {envsuite.__file__}, expected the copy in {SIM2REAL}")

import mujoco  # noqa: E402
from envsuite import sim as ES  # noqa: E402
from envsuite.contract import WHEEL_MASK  # noqa: E402
from envsuite.scenarios import Stress, trial_terrain  # noqa: E402
from envsuite.realism import Realism, RealismState  # noqa: E402
import surfaces  # noqa: E402
import world_events as WE  # noqa: E402


class EnvWorld:
    def __init__(self, scenario: str, policy: str, deploy: str | None = None, suite: str | None = None,
                 assets_dir: str | None = None, seed: int = 0, surface=None, stress=None, realism=None,
                 events=None, wheel_vnl: float | None = None):
        from envsuite.api import normalise_suite
        from envsuite.real_bench import _Ctx
        assets = str(assets_dir or os.environ.get("DHAV_ASSETS_DIR") or ASSETS)
        ctx = _Ctx(policy, deploy, assets, normalise_suite(suite))
        self.name = scenario
        self.profile = ctx.profile
        self.env, self.trial = ctx.scenario(scenario)
        # factor events / stress overlays before payload & push setup
        if events:
            if events.get("payload") is not None:
                self.trial = replace(self.trial, payload=events["payload"])
            if events.get("pushes"):
                self.trial = replace(self.trial, pushes=list(self.trial.pushes) + list(events["pushes"]))
        if stress:
            base = self.trial.stress or Stress()
            self.trial = replace(self.trial, stress=replace(base, **stress))
        self.model = m = ctx.model(scenario)
        if surface not in (None, "", "none"):
            surfaces.apply_surface(m, surface, seed=seed)
        self.rz = None
        rz_fields = dict(realism or {})
        r = Realism(**{k: v for k, v in rz_fields.items() if k in Realism.__dataclass_fields__})
        if r.active:
            self.rz = RealismState(r, np.random.default_rng(int(seed) + 7919), m, ctx.contract, WHEEL_MASK)
            m = self.model = self.rz.model
        self.data = d = mujoco.MjData(m)
        c = self.c = ES.apply_hw_limits(ctx.contract, self.profile)
        self.rb = rb = ES.Robot(m, c)
        st = self.trial.stress
        # the suite profile names the plant: p50 (measured legs, 14 N.m / 34 rad/s wheel) from v1.2.3, the
        # deploy.yaml DC law ("legacy") for an older suite asked for by name
        self.plant = getattr(self.profile, "plant", "legacy")
        self.wheel_vnl = None
        if self.plant == "p50":
            from envsuite import plant as ESP
            self.wheel_vnl = float(ESP.WHEEL_NO_LOAD if wheel_vnl in (None, 0, 0.0) else wheel_vnl)
            if not (ESP.WHEEL_NO_LOAD_RANGE[0] <= self.wheel_vnl <= ESP.WHEEL_NO_LOAD_RANGE[1]):
                raise ValueError(f"wheel no-load {self.wheel_vnl:g} rad/s is outside the measured "
                                 f"{ESP.WHEEL_NO_LOAD_RANGE[0]:g}-{ESP.WHEEL_NO_LOAD_RANGE[1]:g} rad/s")
        self.motor = ES.stress_motor(c, st, self.profile, wheel_vnl=self.wheel_vnl)
        self.terrain = trial_terrain(self.env, self.trial)
        kp_up = (self.rz.r.kp_up_scale if self.rz and self.rz.r.kp_up_scale else 1.0)
        self.stiff = c.stiffness * np.where(WHEEL_MASK, 1.0, (st.kp_scale if st else 1.0) * kp_up)
        kd_leg = (self.rz.r.leg_kd_scale if self.rz and self.rz.r.leg_kd_scale else 1.0)
        kd_wh = (self.rz.r.wheel_kd_scale if self.rz and self.rz.r.wheel_kd_scale else 1.0)
        self.damping = c.damping * np.where(WHEEL_MASK, kd_wh, kd_leg)
        self.pos_mask = np.array([k == "position" for k in c.kind])
        self.sim_dt = float(m.opt.timestep)
        self.decim = max(1, int(round(c.policy_dt / self.sim_dt)))
        self.policy_dt = self.decim * self.sim_dt
        self.notes = []
        self._power_w = 0.0
        self._tau_last = None          # (torque, joint speed) of the latest physics step, for the dwell rule
        self._tau_frac: list = []      # per policy period: torque / what the motor can give at that speed
        self.seed = int(seed)
        if st and (st.cmd_delay_leg_s or st.cmd_delay_wheel_s or st.obs_delay_s):
            self.notes.append("body.py replaces envsuite's synthetic cmd_delay with real Pi compute + --bus-delay-ms "
                              "on the 200 Hz motor loop, and applies max(--obs-delay-ms, st.obs_delay_s) sensor age")

        # initial state: default stance on the start pad (run_trial)
        mujoco.mj_resetData(m, d)
        d.qpos[rb.free_q:rb.free_q + 3] = [0.0, 0.0, self.terrain.height_at(0.0, 0.0) + c.init_pos_z]
        d.qpos[rb.free_q + 3:rb.free_q + 7] = [1, 0, 0, 0]
        rng = np.random.default_rng(seed)
        jitter = np.zeros(len(c.joint_names))
        if self.profile.init_jitter_rad:
            j = self.profile.init_jitter_rad
            jitter = np.where(WHEEL_MASK, 0.0, rng.uniform(-j, j, len(c.joint_names)))
        d.qpos[rb.qadr] = c.default_joint_pos + jitter
        self.pl_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "eval_payload")
        self.pl_attached = True
        if self.pl_body >= 0 and self.trial.payload_attach_s is not None:
            self.pl_mass, self.pl_inertia = float(m.body_mass[self.pl_body]), m.body_inertia[self.pl_body].copy()
            m.body_mass[self.pl_body] = 1e-6
            m.body_inertia[self.pl_body] = 1e-9
            self.pl_attached = False
        self.mass_now = float(rb.mass) - (0.0 if self.pl_attached or self.pl_body < 0 else self.pl_mass)
        mujoco.mj_forward(m, d)

        self.default_targets = c.default_joint_pos.astype(np.float64).copy()
        self.default_targets[~self.pos_mask] = 0.0
        # wire order: the Pi sends targets in POLICY joint order; envsuite's contract uses the same names
        self.sched = ES.CommandSchedule(self.env, self.trial, self.policy_dt)
        self.max_time = self.sched.max_steps * self.policy_dt
        self.pushes = [dict(p=p, start=p.t, fired=p.t is not None, force=np.asarray(p.force, np.float64))
                       for p in self.trial.pushes]
        self.x_start = float(d.qpos[rb.free_q])
        self.step_count = 0
        self.termination = None
        self.cmd = np.zeros(3)
        self.measuring = False
        self._vx, self._cmdvx, self.max_tilt = [], [], 0.0
        self.hag = float(d.qpos[rb.free_q + 2] - self.terrain.height_at(0.0, 0.0))
        self._filtered_tgt = None

    def settle(self, seconds: float) -> dict:
        """Stand on the pad under the low-level PD before the run starts, as the robot does on eval day (imp.txt
        line 16: "Robot starts from a standing pose"). The bench spawns it at the exact stance angles; a real robot
        has been holding that stance against gravity, so its legs sit a little below it and its wheels have settled
        into the ground. Rewinds the clock afterwards, so the scenario's command schedule is untouched."""
        if seconds <= 0:
            return {"settle_s": 0.0, "sag_rad": 0.0}
        q0 = self.data.qpos[self.rb.qadr].copy()
        for _ in range(int(round(seconds / self.sim_dt))):
            self.step(self.default_targets)
        sag = float(np.abs(self.data.qpos[self.rb.qadr] - q0)[~WHEEL_MASK].max())
        self.data.time = 0.0
        self.step_count = 0
        self.x_start = float(self.data.qpos[self.rb.free_q])
        self.max_tilt = 0.0
        self._vx.clear()
        self._cmdvx.clear()
        self._tau_frac.clear()
        mujoco.mj_forward(self.model, self.data)
        pos = self.data.xpos[self.rb.base_id]
        self.hag = float(pos[2] - self.terrain.height_at(pos[0], pos[1]))
        return {"settle_s": round(float(seconds), 3), "sag_rad": round(sag, 5)}

    @staticmethod
    def scenarios(suite: str | None = None) -> list[str]:
        from envsuite.api import normalise_suite
        from envsuite.bench_scenarios import SCENARIO_BUILDERS
        from envsuite.suites import get_profile
        return list(SCENARIO_BUILDERS) + list(get_profile(normalise_suite(suite)).env_ids)

    # ---------------------------------------------------------------- what the robot's sensors read
    def sensors(self):
        """True readings: joint q, dq (POLICY order), IMU orientation (w, x, y, z) and body-frame gyro."""
        d, rb = self.data, self.rb
        R = d.xmat[rb.base_id].reshape(3, 3)
        return (d.qpos[rb.qadr].astype(np.float32), d.qvel[rb.dadr].astype(np.float32),
                d.xquat[rb.base_id].copy(), (R.T @ d.cvel[rb.base_id][:3]).astype(np.float32))

    def base_lin_vel_w(self) -> np.ndarray:
        """Linear velocity of the base origin in world axes (run_trial's own definition, un-rotated)."""
        d, rb = self.data, self.rb
        cv = d.cvel[rb.base_id]
        off = d.subtree_com[rb.base_id] - d.xpos[rb.base_id]
        return np.asarray(cv[3:6] - np.cross(cv[0:3], off), float)

    def command(self) -> np.ndarray:
        """The environment's scheduled command (what the pilot's radio sends). Call once per policy period."""
        d = self.data
        t = d.time
        k, k_start = self.sched.at(t, float(d.qpos[self.rb.free_q]) - self.x_start)
        seg = self.trial.schedule[k]
        cmd = np.array([seg.vx, seg.vy, seg.wz], np.float64)
        if seg.wz_amp:
            cmd[2] += seg.wz_amp * math.sin(2 * math.pi * seg.wz_freq * (t - k_start))
        self.cmd, self.measuring = cmd, (t - k_start) >= seg.settle
        return cmd.astype(np.float32)

    def on_targets(self, tgt) -> np.ndarray:
        """Filter + wheel-clip new Pi targets (sim.py line 509)."""
        out = np.asarray(tgt, float)
        if self.rz is not None:
            out = self.rz.filter_action(out)
            c = self.rz.r.wheel_clip
            if c:
                out = np.where(WHEEL_MASK, np.clip(out, -c, c), out)
        self._filtered_tgt = out
        return out

    def policy_tick(self) -> None:
        """Voltage sag with power when sag_per_kw is set."""
        if self.rz is None or not self.rz.r.sag_per_kw:
            return
        st = self.trial.stress or Stress()
        fv = self.rz.voltage_factor(self._power_w)
        self.motor = ES.stress_motor(self.c, replace(st, voltage=st.voltage * fv), self.profile,
                                     wheel_vnl=self.wheel_vnl)

    # ---------------------------------------------------------------- one physics step
    def step(self, targets) -> None:
        m, d, rb = self.model, self.data, self.rb
        t = d.time
        if not self.pl_attached and self.trial.payload_attach_s is not None and t >= self.trial.payload_attach_s - 1e-9:
            m.body_mass[self.pl_body], m.body_inertia[self.pl_body] = self.pl_mass, self.pl_inertia
            self.pl_attached, self.mass_now = True, float(rb.mass)
        bx = float(d.qpos[rb.free_q])
        for p in self.pushes:
            if not p["fired"] and p["p"].x is not None and bx >= p["p"].x:
                p["start"], p["fired"] = t, True
        tg = np.asarray(self._filtered_tgt if self._filtered_tgt is not None else targets, np.float64)
        qq, vv = d.qpos[rb.qadr].copy(), d.qvel[rb.dadr]
        if self.rz is not None:
            qq = self.rz.encoder(qq)
        tau = np.where(self.pos_mask, self.stiff * (tg - qq) - self.damping * vv, self.damping * (tg - vv))
        clipped = self.motor.clip(tau, vv)
        tau = clipped[0] if isinstance(clipped, tuple) else clipped
        if self.rz is not None:
            tau = self.rz.torque(tau, vv, self.sim_dt)
        ctrl = tau / rb.gear
        ctrl = np.where(rb.ctrl_limited, np.clip(ctrl, rb.mjcf_ctrl_lo, rb.mjcf_ctrl_hi), ctrl)
        d.ctrl[rb.act] = ctrl
        self._power_w = float(np.sum(np.abs(tau * vv)))
        self._tau_last = (np.asarray(tau, float).copy(), np.asarray(vv, float).copy())
        d.xfrc_applied[rb.base_id, :] = 0.0
        for p in self.pushes:
            s0 = p["start"]
            if s0 is not None and s0 <= d.time < s0 + p["p"].duration:
                f = p["force"]
                if p["p"].dv is not None:
                    f = f / max(np.linalg.norm(f), 1e-12) * self.mass_now * p["p"].dv / p["p"].duration
                d.xfrc_applied[rb.base_id, :3] += f
        if self.rz is not None:
            d.xfrc_applied[rb.base_id, :3] += self.rz.external_force(d, self.sim_dt)
        mujoco.mj_step(m, d)
        d.xfrc_applied[rb.base_id, :] = 0.0
        self.step_count += 1

    # ---------------------------------------------------------------- termination (once per policy period)
    def check(self) -> str | None:
        m, d, rb, env = self.model, self.data, self.rb, self.env
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            self.termination = "sim_unstable"
            return self.termination
        R = d.xmat[rb.base_id].reshape(3, 3)
        cv = d.cvel[rb.base_id]
        off = d.subtree_com[rb.base_id] - d.xpos[rb.base_id]
        lin_b = R.T @ (cv[3:6] - np.cross(cv[0:3], off))
        roll, pitch, _ = ES._rot_rpy(R)
        pos = d.xpos[rb.base_id]
        self.hag = float(pos[2] - self.terrain.height_at(pos[0], pos[1]))
        self.max_tilt = max(self.max_tilt, math.degrees(max(abs(roll), abs(pitch))))
        if self.measuring:
            self._vx.append(float(lin_b[0]))
            self._cmdvx.append(float(self.cmd[0]))
        limits = getattr(self.motor, "limits", None)     # the measured plant; the legacy DC law has no limits()
        if limits is not None and self._tau_last is not None:
            lo, hi = limits(self._tau_last[1])
            self._tau_frac.append(WE.torque_fraction(self._tau_last[0], lo, hi).astype(np.float32))
        trunk_hit = False
        for i in range(d.ncon):
            con = d.contact[i]
            b1, b2 = m.geom_bodyid[con.geom1], m.geom_bodyid[con.geom2]
            r1, r2 = b1 in rb.robot_bodies, b2 in rb.robot_bodies
            if (con.geom1 in rb.base_geoms and not r2) or (con.geom2 in rb.base_geoms and not r1):
                trunk_hit = True
        lim = math.radians(ES.TILT_LIMIT_DEG)
        if (max(abs(roll), abs(pitch)) >= lim) if self.profile.tilt_inclusive else (abs(roll) > lim or abs(pitch) > lim):
            self.termination = "tilt"
        elif self.hag < ES.MIN_BASE_HEIGHT:
            self.termination = "base_height"
        elif trunk_hit:
            self.termination = "trunk_contact"
        elif env.course_end is not None and pos[0] >= env.course_end:
            self.termination = "completed"
        elif env.half_width is not None and abs(pos[1]) > env.half_width:
            self.termination = "lane_exit" if env.dash is not None else "off_course"
        elif self.sched.dash is not None and self.sched.done:
            self.termination = "completed"
        elif self.sched.dash is not None and self.sched.stalled(d.time, float(pos[0]) - self.x_start):
            self.termination = "stalled"
        elif d.time >= self.max_time - 1e-9:
            self.termination = "timeout"
        return self.termination

    def summary(self) -> dict:
        d, rb = self.data, self.rb
        cmd_vx = float(np.mean(self._cmdvx)) if self._cmdvx else 0.0
        progress = (float(np.clip(np.mean(self._vx) / cmd_vx, -1.0, 1.5)) if cmd_vx > 0.1 and self._vx else 1.0)
        legacy_w = float(np.abs(np.asarray(self.c.velocity_limit))[WHEEL_MASK][0])
        # the suite's own success rule (envsuite.real_bench._summarise): ended by time-out or course end, and
        # covered at least PROGRESS_MIN of the commanded forward speed
        from envsuite.real_bench import PROGRESS_MIN
        ok = bool(self.termination in ("timeout", "completed") and progress >= PROGRESS_MIN)
        out = dict(scenario=self.name, trial=self.trial.name, termination=self.termination or "running",
                   plant=self.plant, wheel_vnl=self.wheel_vnl if self.plant == "p50" else legacy_w,
                   suite=self.profile.version,
                   fell=self.termination in ES.FALL_REASONS, t=round(float(d.time), 3),
                   distance_x_m=round(float(d.qpos[rb.free_q]) - self.x_start, 3),
                   lateral_y_m=round(float(d.qpos[rb.free_q + 1]), 3), base_height_m=round(self.hag, 3),
                   max_tilt_deg=round(self.max_tilt, 1), mean_vx_mps=round(float(np.mean(self._vx)), 3)
                   if self._vx else None, mean_cmd_vx_mps=round(cmd_vx, 3), progress=round(progress, 3))
        out["pass"] = ok
        out["progress_min"] = PROGRESS_MIN
        # benchmark section 5: no joint above 80 % of its available torque for more than 0.1 s (same rule and
        # same sampling as the drive world). The HIL scorer applies it on top of the suite's own pass.
        out["torque_dwell"] = (WE.torque_dwell(np.asarray(self._tau_frac, float), self.policy_dt,
                                               list(self.c.joint_names))
                               if self._tau_frac else {"measured": False, "fail": False, "longest_s": 0.0,
                                                       "joint": None, "group": None})
        if self.sched.dash is not None:
            out["dash"] = {"go_start_s": self.sched.go_start, "t_cross_s": self.sched.t_cross,
                           "distance_m": self.env.dash.distance}
        if self.rz is not None:
            out["realism"] = self.rz.describe()
            out["realism_end"] = self.rz.finish()
        return out
