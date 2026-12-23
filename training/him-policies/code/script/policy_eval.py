"""Evaluate a checkpoint: speed sweep, dash, turning, composite run, stress axes.

Every scenario starts from the base task's training env with all randomization
pinned to nominal (no pushes, nominal payload, ground friction 0.6) except the
quantity the scenario varies. Observation noise and the base task's actuator
delay stay on: the policy meets them on the robot too. Self-collision is
simulated and the episode ends past 70 deg tilt, as in the ``target`` recipe.

Scenarios (``--scenarios``, comma-separated):

  sweep      forward commands ``--sweep`` (start:stop:step), all in parallel,
             from standstill. Per command: survival, mean speed and error after
             ``--settle`` s, peak speed, cost of transport, saturation, tilt.
             Gives the maximum reliable speed (section "metrics" below).
  dash       standing start, step to ``--dash_vx`` (default: the sweep's maximum
             reliable speed, else 2.5), straight, until 100 m; nominal and with
             10 kg at +14 cm COM height. Per-step telemetry is recorded.
  turn       forward at 0.8 x the dash speed with a 0.2 Hz sinusoidal yaw-rate
             command of 0.5 / 1.0 / 1.5 rad/s amplitude, 20 s. Telemetry.
  composite  holds at 0.5 / 1 / 2 / 2.5 / 3 m/s, then at 2 m/s: a 1.1 m/s
             lateral push, +10 kg payload, a mu 0.3 friction patch, a stop.
             Telemetry.
  stress     one axis at a time at ``--stress_vx`` (``--axes`` to select):
             payload, payload COM height, supply voltage, motor torque
             constant, leg kp, command delay, observation delay, friction,
             lateral push, rolling resistance, obstacle height, slope.

Telemetry fields (``telemetry_<scenario>.npz``, one row per 50 Hz step, one
column per env) are listed in ``FIELDS``; ``meta.json`` holds joint and body
names and the scenario settings. ``script/policy_report.py`` turns an output
folder into the selection metrics and the standard plots.

Usage:
    python script/policy_eval.py --ckpt RUN/model_2499.pt --method him --out runs/eval/him \
        [--scenarios sweep,dash,turn,composite,stress] [--device cuda:0] [--history 25]
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

NOMINAL_MU = 0.6
WHEEL_RADIUS_M = 0.086
TILT_LIMIT_DEG = 70.0
G = 9.81

# axis -> (values, training range (lo, hi) of the target_s2r recipe, unit)
AXES = {
    "payload_kg": ((0.0, 5.0, 10.0, 15.0, 20.0), (-1.0, 12.0), "kg"),
    "payload_com_z_cm": ((0.0, 7.0, 14.0, 20.0), (-3.0, 14.0), "cm at 10 kg"),
    "voltage": ((1.0, 0.9, 0.8, 0.7), (0.85, 1.05), "factor"),
    "torque_constant": ((1.0, 0.85, 0.7), (0.9, 1.1), "factor"),
    "leg_kp": ((1.0, 0.8, 0.6), (0.9, 1.1), "scale"),
    "command_delay_ms": ((0.0, 10.0, 20.0, 40.0, 60.0), (0.0, 40.0), "ms"),
    "observation_delay_ms": ((0.0, 20.0, 40.0), (0.0, 20.0), "ms"),
    "friction": ((1.0, 0.6, 0.3, 0.15, 0.08), (0.04, 1.5), "mu"),
    "lateral_push_mps": ((0.0, 0.75, 1.1, 1.5, 2.0), (0.0, 1.2), "m/s"),
    "rolling_resistance": ((0.0, 0.03, 0.06, 0.1), (0.006, 0.058), "Crr"),
    "obstacle_cm": ((0.0, 5.0, 10.0, 15.0), (2.0, 10.0), "cm"),
    "slope_deg": ((0.0, 10.0, 20.0, 25.0), (0.0, 25.0), "deg"),
}

FIELDS = {
    "t": "s", "cmd_twist": "m/s, m/s, rad/s", "v_b_true": "m/s body", "v_b_est": "m/s body",
    "z_latent": "-", "wheel_contact_est": "probability", "wheel_clearance_est": "m",
    "gyro_true": "rad/s body", "grav_true": "unit body", "obs_frame": "policy input, newest frame",
    "rpy": "rad", "p_w": "m world", "h_ground": "m", "com_w": "m world", "vcom_w": "m/s world",
    "com_margin": "m (positive = inside the support polygon)", "q": "rad", "qd": "rad/s",
    "q_margin": "rad to the nearer limit (legs)", "tau": "N m", "tau_avail": "N m",
    "a_raw": "-", "p_mech": "W", "wheel_omega": "rad/s", "axle_v_fwd": "m/s", "slip": "m/s",
    "f_contact_w": "N world", "contact": "bool", "self_contact": "count", "trunk_contact": "bool",
    "body_pose_w": "m, quaternion wxyz", "reward": "per-step weighted terms", "done": "bool",
}


# --- STACK ---
def _env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val:
        raise SystemExit(f"[eval] {name} is not set (source your stack config first)")
    return val


def load_stack(history: int):
    if history > 0:
        os.environ[_env("PULSAR_HISTORY_ENV")] = str(history)
    stack = Path(_env("PULSAR_STACK_DIR")).resolve()
    os.chdir(stack)
    sys.path[:0] = [str(REPO), str(stack)]
    importlib.import_module("mjlab.tasks")
    importlib.import_module(_env("PULSAR_TASK_MODULE"))
    return _env("PULSAR_BASE_TASK")


# --- ENV CONFIG ---
def _pin_payload(cfg, kg: float, com_z: float = 0.0) -> None:
    from adapt import recipes

    term = cfg.events["base_inertia"]
    alpha = 0.5 * math.log((recipes.TRUNK_KG + kg) / recipes.TRUNK_KG)
    cfg.events["base_inertia"] = dataclasses.replace(
        term, mode="startup", interval_range_s=None, is_global_time=False,
        params={**term.params, "alpha_range": (alpha, alpha), "t1_range": (0.0, 0.0),
                "t2_range": (0.0, 0.0), "t3_range": (com_z, com_z), "zero_frac": 0.0,
                "fixed_zero": False},
    )


def _set_delays(cfg, lag_substeps: int) -> None:
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    acts = tuple(dataclasses.replace(a, delay_min_lag=lag_substeps, delay_max_lag=lag_substeps,
                                     delay_update_period=0, delay_hold_prob=0.0)
                 for a in art.actuators)
    cfg.scene.entities["robot"] = dataclasses.replace(
        robot, articulation=dataclasses.replace(art, actuators=acts))


def _terrain(cfg, kind: str, value: float) -> None:
    from mjlab.terrains import (
        HfDiscreteObstaclesTerrainCfg,
        HfPyramidSlopedTerrainCfg,
        TerrainGeneratorCfg,
    )

    if kind == "obstacles":
        sub = HfDiscreteObstaclesTerrainCfg(
            proportion=1.0, obstacle_height_mode="choice", obstacle_width_range=(0.3, 1.0),
            obstacle_height_range=(value / 100.0, value / 100.0), num_obstacles=800,
            platform_width=3.0, horizontal_scale=0.2)
    else:  # an ascending ramp: the start platform is the pyramid's bottom
        sub = HfPyramidSlopedTerrainCfg(
            proportion=1.0, slope_range=(math.tan(math.radians(value)),) * 2, platform_width=3.0,
            inverted=True, horizontal_scale=0.2)
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = TerrainGeneratorCfg(
        seed=0, size=(80.0, 80.0), border_width=10.0, num_rows=1, num_cols=1, curriculum=False,
        difficulty_range=(1.0, 1.0), sub_terrains={kind: sub})
    cfg.scene.terrain.max_init_terrain_level = None


def build_cfg(base: str, num_envs: int, seconds: float, axis: str = "", value: float = 0.0):
    """The base training env with everything pinned to nominal except ``axis``."""
    from mjlab.envs import mdp as envs_mdp
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.tasks.registry import load_env_cfg

    from adapt import recipes, s2r

    cfg = load_env_cfg(base)
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = seconds + 5.0
    cfg.curriculum = {}
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    recipes._tilt(cfg)
    recipes._self_collision(cfg)
    recipes._nan_reset(cfg)

    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x = (0.0, 0.0)
    tw.ranges.lin_vel_y = (0.0, 0.0)
    tw.ranges.ang_vel_z = (0.0, 0.0)
    tw.heading_command = False
    tw.ranges.heading = None
    for lane in ("rel_standing_envs", "rel_atcap_envs", "rel_forward_envs", "rel_probe_envs",
                 "rel_lowspeed_envs", "rel_heading_envs"):
        if hasattr(tw, lane):
            setattr(tw, lane, 0.0)
    tw.resampling_time_range = (1e6, 1e6)
    pose = cfg.commands.get("base_pose")
    if pose is not None:
        pose.ranges.height = (0.0, 0.0)
        pose.ranges.pitch = (0.0, 0.0)
        pose.ranges.roll = (0.0, 0.0)
        pose.rel_default_envs = 1.0
        pose.resampling_time_range = (1e6, 1e6)

    cfg.events.pop("push_robot", None)
    _pin_payload(cfg, 0.0)
    cfg.events["foot_friction"].params["ranges"] = (NOMINAL_MU, NOMINAL_MU)
    cfg.events["foot_friction"] = dataclasses.replace(cfg.events["foot_friction"], mode="startup")

    if axis == "payload_kg":
        _pin_payload(cfg, value)
    elif axis == "payload_com_z_cm":
        _pin_payload(cfg, 10.0, value / 100.0)
    elif axis in ("voltage", "torque_constant"):
        kv = value if axis == "voltage" else 1.0
        kt = value if axis == "torque_constant" else 1.0
        cfg.events["motor_envelope"] = EventTermCfg(
            func=s2r.motor_envelope, mode="reset",
            params={"strength_range": (kt, kt), "voltage_range": (kv, kv)})
    elif axis == "leg_kp":
        cfg.events["leg_pd_gains"] = EventTermCfg(
            func=s2r.leg_pd_gains, mode="reset",
            params={"kp_range": (value, value), "kd_range": (1.0, 1.0)})
    elif axis == "command_delay_ms":
        _set_delays(cfg, int(round(value / (1000.0 * cfg.sim.mujoco.timestep))))
    elif axis == "observation_delay_ms":
        lag = int(round(value / (1000.0 * cfg.sim.mujoco.timestep * cfg.decimation)))
        for name in recipes.OBS_DELAY_TERMS:
            term = cfg.observations["actor"].terms[name]
            term.delay_min_lag = lag
            term.delay_max_lag = lag
    elif axis == "friction":
        cfg.events["foot_friction"].params["ranges"] = (value, value)
    elif axis == "lateral_push_mps" and value > 0:
        cfg.events["push_robot"] = EventTermCfg(
            func=envs_mdp.push_by_setting_velocity, mode="interval", interval_range_s=(1.0, 1.5),
            params={"velocity_range": {"y": (-value, value)}})
    elif axis == "rolling_resistance" and value > 0:
        recipes._rolling(cfg)
        cfg.events["wheel_rolling"].params["ranges"] = (value * WHEEL_RADIUS_M,) * 2
        cfg.events["wheel_torsion"].params["ranges"] = (0.02, 0.02)
    elif axis == "obstacle_cm" and value > 0:
        _terrain(cfg, "obstacles", value)
    elif axis == "slope_deg" and value > 0:
        _terrain(cfg, "slope", value)
    return cfg


# --- POLICY ---
class Rollout:
    """One env + policy; commands are written per env and per step."""

    def __init__(self, base, cfg, ckpt, method, device):
        import torch

        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import RslRlVecEnvWrapper
        from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

        from adapt.methods import apply_method
        from adapt.privileged import add_groups
        from adapt.runner import make_runner_cls

        add_groups(cfg, method)  # privileged inputs of teacher-style policies
        rl_cfg = load_rl_cfg(base)
        if method == "baseline":
            runner_cls = load_runner_cls(base)
        else:
            rl_cfg = apply_method(rl_cfg, method)
            runner_cls = make_runner_cls(load_runner_cls(base))
        self.env = ManagerBasedRlEnv(cfg=cfg, device=device)
        self.venv = RslRlVecEnvWrapper(self.env, clip_actions=rl_cfg.clip_actions)
        runner = runner_cls(self.venv, dataclasses.asdict(rl_cfg), device=device)
        runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
        self.policy = runner.get_inference_policy(device=device)
        self.actor = runner.alg.get_policy()
        self.twist = self.env.command_manager.get_term("twist")
        vel = cfg.observations["critic"].terms.get("base_lin_vel")
        self.vel_scale = float(vel.scale) if vel is not None and vel.scale else 1.0
        self.torch = torch
        self.tel = Telemetry(self.env)

    def set_command(self, cmd) -> None:
        self.twist.vel_command_b[:] = cmd

    def run(self, steps: int, command_fn, record: bool, events=None):
        """Step ``steps`` times; ``command_fn(t) -> [N, 3]``; ``events[step](env)`` hooks."""
        torch = self.torch
        self.set_command(command_fn(0.0))
        obs = self.venv.get_observations()
        rows = []
        alive = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.env.device)
        with torch.inference_mode():
            for k in range(steps):
                t = k * self.env.step_dt
                if events and k in events:
                    events[k](self.env)
                self.set_command(command_fn(t))
                est = self.actor.estimate(obs) if hasattr(self.actor, "estimate") else {}
                if "v_b_est" in est:
                    est["v_b_est"] = est["v_b_est"] / self.vel_scale
                actions = self.policy(obs)
                obs, _, dones, _ = self.venv.step(actions)
                row = self.tel.sample(t, actions, obs, est, dones, full=record)
                alive &= ~row["fell"]
                rows.append(row)
        return rows

    def close(self) -> None:
        self.env.close()


class Telemetry:
    """Per-step physical quantities of every env (see ``FIELDS``)."""

    def __init__(self, env):
        import torch

        self.torch = torch
        self.env = env
        robot = env.scene["robot"]
        self.robot = robot
        self.joint_names = list(robot.joint_names)
        self.body_names = list(robot.body_names)
        self.wheel_j = robot.find_joints(".*_wheel_joint")[0]
        self.leg_j = [i for i in range(len(self.joint_names)) if i not in self.wheel_j]
        wheel_b = robot.find_bodies(".*_wheel")[0]
        self.wheel_b = wheel_b
        self.wheel_names = [self.body_names[i] for i in wheel_b]
        # counter-clockwise from above: FL, RL, RR, FR
        order = ["FL", "RL", "RR", "FR"]
        self.ccw = [next(i for i, n in enumerate(self.wheel_names) if n.startswith(p)) for p in order]
        self.root_global = int(robot.indexing.body_ids[0])
        self.acts = []
        for act in robot.actuators:
            if all(getattr(act, f, None) is not None
                   for f in ("saturation_effort", "velocity_limit_motor", "force_limit")):
                self.acts.append((act, [self.joint_names.index(n) for n in act.target_names]))
        from mjlab.sensor import ContactSensor

        self.self_sensors = [n for n, sensor in env.scene.sensors.items()
                             if n.startswith("self_") and isinstance(sensor, ContactSensor)]
        print(f"[eval] telemetry: {len(self.self_sensors)} self-contact sensors, "
              f"{len(self.acts)} motor groups, wheels {self.wheel_names}")
        self.reward_names = list(env.reward_manager.active_terms)
        self.term_names = list(env.termination_manager.active_terms)
        self.prev_com = None

    def _tau_avail(self, qd):
        torch = self.torch
        avail = torch.full_like(qd, float("nan"))
        for act, ids in self.acts:
            v = qd[:, ids].abs()
            sat, vnl, cap = act.saturation_effort, act.velocity_limit_motor, act.force_limit
            avail[:, ids] = torch.minimum((sat * (1.0 - v / vnl)).clamp(min=0.0), cap)
        return avail

    def _com_margin(self, com_xy, wheel_xy, contact):
        torch = self.torch
        n = com_xy.shape[0]
        margin = torch.full((n,), float("nan"), device=com_xy.device)
        pts = wheel_xy[:, self.ccw]
        con = contact[:, self.ccw]
        for e in range(n):
            p = pts[e][con[e]]
            if len(p) < 3:
                continue
            d = []
            for i in range(len(p)):
                a, b = p[i], p[(i + 1) % len(p)]
                edge, rel = b - a, com_xy[e] - a
                d.append((edge[0] * rel[1] - edge[1] * rel[0]) / edge.norm().clamp(min=1e-6))
            margin[e] = torch.stack(d).min()
        return margin

    def sample(self, t, actions, obs, est, dones, full: bool) -> dict:
        torch = self.torch
        env, data = self.env, self.robot.data
        g = data.projected_gravity_b
        tilt = torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1.0, 1.0)))
        qd, tau = data.joint_vel, data.qfrc_actuator
        p_mech = tau * qd
        trunk = env.scene["trunk_ground_touch"].data.found if "trunk_ground_touch" in env.scene.sensors else None
        fell = (tilt > TILT_LIMIT_DEG) | env.reset_terminated
        mass = data.model.body_mass[:, data.indexing.body_ids].sum(-1)
        row = {
            "t": t, "vx": data.root_link_lin_vel_b[:, 0].clone(), "cmd_vx": self._cmd()[:, 0].clone(),
            "speed": data.root_link_lin_vel_b[:, :2].norm(dim=-1), "power": p_mech.abs().sum(-1),
            "tilt": tilt, "fell": fell.clone(), "mass": mass,
            "sat": (tau.abs() >= 0.95 * self._tau_avail(qd).nan_to_num(1e9)).float().mean(-1),
            "x_w": data.root_link_pos_w[:, :2].clone(),
        }
        if not full:
            return row
        wheel_omega = qd[:, self.wheel_j]
        quat = data.root_link_quat_w
        yaw = torch.atan2(2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
                          1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2))
        roll = torch.atan2(2 * (quat[:, 0] * quat[:, 1] + quat[:, 2] * quat[:, 3]),
                           1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2))
        pitch = torch.asin((2 * (quat[:, 0] * quat[:, 2] - quat[:, 3] * quat[:, 1])).clamp(-1, 1))
        heading = torch.stack([torch.cos(yaw), torch.sin(yaw)], dim=-1)
        axle_v = data.body_link_lin_vel_w[:, self.wheel_b, :2]
        axle_v_fwd = (axle_v * heading.unsqueeze(1)).sum(-1)
        cs = env.scene["wheels_ground_contact"].data
        contact = cs.found > 0
        com = env.sim.data.subtree_com[:, self.root_global]
        vcom = (com - self.prev_com) / env.step_dt if self.prev_com is not None else torch.zeros_like(com)
        self.prev_com = com.clone()
        lim = data.joint_pos_limits
        q = data.joint_pos
        q_margin = torch.minimum(q - lim[..., 0], lim[..., 1] - q)[:, self.leg_j]
        wheel_pos = data.body_link_pos_w[:, self.wheel_b]
        reward = env.reward_manager._step_reward.clone()
        self_contact = torch.zeros(env.num_envs, device=env.device)
        for name in self.self_sensors:
            self_contact += (env.scene[name].data.found > 0).any(-1).float()
        row.update({
            "cmd_twist": self._cmd().clone(), "v_b_true": data.root_link_lin_vel_b.clone(),
            "gyro_true": data.root_link_ang_vel_b.clone(), "grav_true": g.clone(),
            "obs_frame": obs["actor"].clone(),
            "rpy": torch.stack([roll, pitch, yaw], dim=-1), "p_w": data.root_link_pos_w.clone(),
            "h_ground": data.root_link_pos_w[:, 2].clone(), "com_w": com.clone(), "vcom_w": vcom,
            "com_margin": self._com_margin(com[:, :2], wheel_pos[..., :2], contact),
            "q": q.clone(), "qd": qd.clone(), "q_margin": q_margin, "tau": tau.clone(),
            "tau_avail": self._tau_avail(qd), "a_raw": actions.clone(), "p_mech": p_mech,
            "wheel_omega": wheel_omega.clone(), "axle_v_fwd": axle_v_fwd,
            "slip": wheel_omega * WHEEL_RADIUS_M - axle_v_fwd,
            "f_contact_w": cs.force.clone(), "contact": contact.float(), "self_contact": self_contact,
            "trunk_contact": (trunk > 0).any(-1).float() if trunk is not None else torch.zeros_like(tilt),
            "body_pose_w": torch.cat([data.body_link_pos_w, data.body_link_quat_w], dim=-1),
            "reward": reward, "done": dones.float(),
        })
        for k, v in est.items():
            row[k] = v.clone()
        return row

    def _cmd(self):
        return self.env.command_manager.get_command("twist")


# --- SUMMARIES ---
def _stack(rows, key):
    import torch

    return torch.stack([r[key] for r in rows]).cpu()


def summarize(rows, settle_s: float, cmd_vx=None) -> list[dict]:
    """Per env: survival, mean speed / error after settle, peak speed, CoT, saturation, tilt."""
    import torch

    fell = _stack(rows, "fell")
    alive_t = (torch.cumsum(fell.int(), 0) == 0)  # alive until the first fall
    t = torch.tensor([r["t"] for r in rows])
    use = alive_t & (t >= settle_s).unsqueeze(-1)
    vx, power, speed = _stack(rows, "vx"), _stack(rows, "power"), _stack(rows, "speed")
    cmd = _stack(rows, "cmd_vx") if cmd_vx is None else cmd_vx
    mass = rows[-1]["mass"].cpu()
    out = []
    for e in range(vx.shape[1]):
        m = use[:, e]
        n = int(m.sum())
        mean = lambda x: float(x[m, e].mean()) if n else float("nan")  # noqa: E731
        p, s = mean(power), mean(speed)
        out.append({
            "survival": float(alive_t[-1, e]), "vx_mean": mean(vx), "vx_err": mean((vx - cmd).abs()),
            "vx_peak": float(vx[alive_t[:, e], e].max()) if alive_t[:, e].any() else float("nan"),
            "cost_of_transport": p / (float(mass[e]) * G * max(s, 0.05)) if n else float("nan"),
            "saturation_share": mean(_stack(rows, "sat")),
            "tilt_peak_deg": float(_stack(rows, "tilt")[alive_t[:, e], e].max()) if alive_t[:, e].any() else float("nan"),
        })
    return out


def save_telemetry(rows, path: Path, reward_names, term_names) -> None:
    keys = [k for k in rows[0] if k in FIELDS or k in ("v_b_est", "z_latent")]
    arrays = {k: np.stack([np.asarray(r[k].cpu() if hasattr(r[k], "cpu") else r[k]) for r in rows])
              for k in keys}
    np.savez_compressed(path, **arrays)
    (path.with_suffix(".fields.json")).write_text(json.dumps(
        {"fields": {k: FIELDS.get(k, "-") for k in keys}, "reward_terms": reward_names,
         "termination_terms": term_names}, indent=1))


# --- SCENARIOS ---
def _const(cmd):
    return lambda t: cmd


def sweep(args, base, out: Path) -> float:
    import torch

    lo, hi, step = (float(x) for x in args.sweep.split(":"))
    cmds = np.round(np.arange(lo, hi + 1e-9, step), 3)
    reps = args.reps
    n = len(cmds) * reps
    cfg = build_cfg(base, n, args.sweep_seconds)
    ro = Rollout(base, cfg, args.ckpt, args.method, args.device)
    vx = torch.tensor(np.repeat(cmds, reps), dtype=torch.float32, device=ro.env.device)
    cmd = torch.zeros(n, 3, device=ro.env.device)
    cmd[:, 0] = vx
    rows = ro.run(int(args.sweep_seconds / ro.env.step_dt), _const(cmd), record=False)
    per_env = summarize(rows, args.settle)
    ro.close()
    results = []
    for i, c in enumerate(cmds):
        envs = per_env[i * reps : (i + 1) * reps]
        agg = {k: float(np.nanmean([e[k] for e in envs])) for k in envs[0]}
        agg["survival"] = float(np.mean([e["survival"] for e in envs]))
        results.append({"cmd_vx": float(c), **agg})
    v_rel = max_reliable_speed(results)
    (out / "sweep.json").write_text(json.dumps({"results": results, "max_reliable_speed": v_rel,
                                                "settle_s": args.settle, "reps": reps}, indent=1))
    print(f"[eval] sweep: maximum reliable speed {v_rel}")
    return v_rel


def max_reliable_speed(results, tol: float = 0.10) -> float:
    best = 0.0
    for r in sorted(results, key=lambda r: r["cmd_vx"]):
        c = r["cmd_vx"]
        ok = r["survival"] >= 1.0 and (c <= 0 or abs(r["vx_mean"] - c) / c <= tol)
        if not ok:
            break
        best = c
    return best


def dash(args, base, out: Path, v: float) -> None:
    import torch

    results = {}
    for label, kg, com_z in (("nominal", 0.0, 0.0), ("payload_10kg_com_14cm", 10.0, 0.14)):
        cfg = build_cfg(base, args.reps, args.dash_seconds)
        _pin_payload(cfg, kg, com_z)
        ro = Rollout(base, cfg, args.ckpt, args.method, args.device)
        cmd = torch.zeros(args.reps, 3, device=ro.env.device)
        cmd[:, 0] = v
        rows = ro.run(int(args.dash_seconds / ro.env.step_dt), _const(cmd), record=True)
        save_telemetry(rows, out / f"telemetry_dash_{label}.npz", ro.tel.reward_names, ro.tel.term_names)
        p = np.stack([r["p_w"].cpu().numpy() for r in rows])  # [T, N, 3]
        rpy = np.stack([r["rpy"].cpu().numpy() for r in rows])
        vxs = np.stack([r["vx"].cpu().numpy() for r in rows])
        fell = np.stack([r["fell"].cpu().numpy() for r in rows]).any(0)
        t = np.array([r["t"] for r in rows])
        per = []
        for e in range(args.reps):
            d = p[:, e, :2] - p[0, e, :2]
            yaw0 = rpy[0, e, 2]
            fwd = d[:, 0] * math.cos(yaw0) + d[:, 1] * math.sin(yaw0)
            lat = -d[:, 0] * math.sin(yaw0) + d[:, 1] * math.cos(yaw0)
            hit = np.nonzero(fwd >= 100.0)[0]
            k = int(hit[0]) if len(hit) else None
            reach = np.nonzero(vxs[:, e] >= 0.9 * v)[0]
            power = np.stack([r["power"][e].item() for r in rows[: (k or len(rows))]])
            per.append({
                "fell": bool(fell[e]), "time_100m_s": float(t[k]) if k is not None else None,
                "time_to_90pct_s": float(t[reach[0]]) if len(reach) else None,
                "lateral_dev_100m_m": float(lat[k]) if k is not None else float(lat[-1]),
                "heading_err_deg": float(np.degrees(rpy[k or -1, e, 2] - yaw0)),
                "cost_of_transport": float(power.mean() / (rows[-1]["mass"][e].item() * G
                                                            * max(float(np.mean(vxs[:, e])), 0.05))),
            })
            results[label] = per
        ro.close()
    (out / "dash.json").write_text(json.dumps({"command_vx": v, "results": results}, indent=1))


def turn(args, base, out: Path, v: float) -> None:
    import torch

    amps = (0.5, 1.0, 1.5)
    n = len(amps) * args.reps
    cfg = build_cfg(base, n, args.turn_seconds)
    ro = Rollout(base, cfg, args.ckpt, args.method, args.device)
    amp = torch.tensor(np.repeat(amps, args.reps), dtype=torch.float32, device=ro.env.device)

    def command(t):
        cmd = torch.zeros(n, 3, device=ro.env.device)
        cmd[:, 0] = 0.8 * v
        cmd[:, 2] = amp * math.sin(2 * math.pi * 0.2 * t)
        return cmd

    rows = ro.run(int(args.turn_seconds / ro.env.step_dt), command, record=True)
    save_telemetry(rows, out / "telemetry_turn.npz", ro.tel.reward_names, ro.tel.term_names)
    margin = np.stack([r["com_margin"].cpu().numpy() for r in rows])
    roll = np.stack([r["rpy"][:, 0].cpu().numpy() for r in rows])
    wz = np.stack([r["gyro_true"][:, 2].cpu().numpy() for r in rows])
    wz_cmd = np.stack([r["cmd_twist"][:, 2].cpu().numpy() for r in rows])
    fell = np.stack([r["fell"].cpu().numpy() for r in rows]).any(0)
    res = [{"amplitude": float(amp[e]), "fell": bool(fell[e]),
            "min_com_margin_m": float(np.nanmin(margin[:, e])),
            "peak_roll_deg": float(np.degrees(np.abs(roll[:, e]).max())),
            "yaw_rate_rms_err": float(np.sqrt(np.mean((wz[:, e] - wz_cmd[:, e]) ** 2)))}
           for e in range(n)]
    ro.close()
    (out / "turn.json").write_text(json.dumps({"command_vx": 0.8 * v, "results": res}, indent=1))


def composite(args, base, out: Path) -> None:
    import torch

    from mjlab.envs import mdp as envs_mdp
    from mjlab.envs.mdp import dr
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    holds = [(0.0, 0.5), (6.0, 1.0), (12.0, 2.0), (18.0, 2.5), (24.0, 3.0), (30.0, 2.0), (52.0, 0.0)]
    seconds = 56.0
    cfg = build_cfg(base, args.reps, seconds)
    ro = Rollout(base, cfg, args.ckpt, args.method, args.device)
    env = ro.env
    dt = env.step_dt
    wheels = SceneEntityCfg("robot", geom_names=(r".*_wheel_collision",))
    wheels.resolve(env.scene)

    def push(e):
        envs_mdp.push_by_setting_velocity(e, None, velocity_range={"y": (1.1, 1.1)})

    def payload(e):
        term = e.event_manager.get_term_cfg("base_inertia")
        params = {**term.params, "alpha_range": (0.5 * math.log((7.312 + 10.0) / 7.312),) * 2,
                  "t1_range": (0.0, 0.0), "t2_range": (0.0, 0.0), "t3_range": (0.14, 0.14),
                  "zero_frac": 0.0, "fixed_zero": False}
        term.func(e, None, **params)

    def friction(mu):
        return lambda e: dr.geom_friction(e, None, ranges=(mu, mu), asset_cfg=wheels,
                                          operation="abs", axes=[0])

    events = {int(32.0 / dt): push, int(36.0 / dt): payload, int(44.0 / dt): friction(0.3),
              int(50.0 / dt): friction(NOMINAL_MU)}

    def command(t):
        v = [c for s, c in holds if t >= s][-1]
        cmd = torch.zeros(args.reps, 3, device=env.device)
        cmd[:, 0] = v
        return cmd

    rows = ro.run(int(seconds / dt), command, record=True, events=events)
    save_telemetry(rows, out / "telemetry_composite.npz", ro.tel.reward_names, ro.tel.term_names)
    timeline = {"holds_s_mps": holds, "push_1.1mps_s": 32.0, "payload_10kg_s": 36.0,
                "friction_0.3_s": [44.0, 50.0], "seconds": seconds}
    (out / "composite.json").write_text(json.dumps({"timeline": timeline,
                                                    "summary": summarize(rows, 1.0)}, indent=1))
    ro.close()


def stress(args, base, out: Path) -> None:
    import torch

    axes = [a for a in args.axes.split(",") if a] or list(AXES)
    path = out / "stress.jsonl"
    for axis in axes:
        values, train, unit = AXES[axis]
        for value in values:
            t0 = time.time()
            cfg = build_cfg(base, args.stress_envs, args.stress_seconds, axis, value)
            ro = Rollout(base, cfg, args.ckpt, args.method, args.device)
            cmd = torch.zeros(args.stress_envs, 3, device=ro.env.device)
            cmd[:, 0] = args.stress_vx
            rows = ro.run(int(args.stress_seconds / ro.env.step_dt), _const(cmd), record=False)
            per = summarize(rows, args.settle)
            ro.close()
            res = {"axis": axis, "value": value, "unit": unit,
                   "in_training_range": train[0] <= value <= train[1],
                   "command_vx": args.stress_vx, "num_envs": args.stress_envs}
            for k in per[0]:
                res[k] = float(np.nanmean([e[k] for e in per]))
            res["wall_s"] = round(time.time() - t0, 1)
            with path.open("a") as f:
                f.write(json.dumps(res) + "\n")
            print(f"[eval] stress {axis}={value}: survival {res['survival']:.2f} "
                  f"vx {res['vx_mean']:.2f}", flush=True)


# --- MAIN ---
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenarios", default="sweep,dash,turn,composite,stress")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--history", type=int, default=0, help="actor history the checkpoint was trained with")
    ap.add_argument("--reps", type=int, default=4, help="envs per command / variant")
    ap.add_argument("--settle", type=float, default=2.0, help="seconds skipped before scoring")
    ap.add_argument("--sweep", default="0.5:4.0:0.1", help="start:stop:step forward commands")
    ap.add_argument("--sweep_seconds", type=float, default=10.0)
    ap.add_argument("--dash_vx", type=float, default=0.0, help="0 = maximum reliable speed")
    ap.add_argument("--dash_seconds", type=float, default=60.0)
    ap.add_argument("--turn_seconds", type=float, default=20.0)
    ap.add_argument("--axes", default="", help="stress axes (default all): " + ",".join(AXES))
    ap.add_argument("--stress_vx", type=float, default=2.0)
    ap.add_argument("--stress_envs", type=int, default=64)
    ap.add_argument("--stress_seconds", type=float, default=10.0)
    args = ap.parse_args()
    args.ckpt = str(Path(args.ckpt).expanduser().resolve())
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    base = load_stack(args.history)

    scenarios = [s for s in args.scenarios.split(",") if s]
    (out / "meta.json").write_text(json.dumps({"args": vars(args), "axes": {
        k: {"values": v[0], "training_range": v[1], "unit": v[2]} for k, v in AXES.items()}}, indent=1))
    v = args.dash_vx
    if "sweep" in scenarios:
        v_rel = sweep(args, base, out)
        v = v or v_rel
    v = v or 2.5
    if "dash" in scenarios:
        dash(args, base, out, v)
    if "turn" in scenarios:
        turn(args, base, out, v)
    if "composite" in scenarios:
        composite(args, base, out)
    if "stress" in scenarios:
        stress(args, base, out)
    print(f"[eval] done -> {out}")


if __name__ == "__main__":
    main()
