"""Numpy-only 50 Hz runner for the exported actor (no torch needed on the robot).

    from runner import Runner
    r = Runner(".")                                   # architecture.json, actor_weights.npz, deploy.yaml
    r.reset()
    every 20 ms:
        targets = r.step(cmd=[vx, vy, wz], ang_vel=imu_gyro, gravity=projected_gravity,
                         q=joint_pos, dq=joint_vel)
        # targets["position"]: 16 joint position targets (legs; wheels hold nan)
        # targets["velocity"]: 16 joint velocity targets (wheels; legs hold nan)

Joint order is ``deploy.yaml`` ``joint_names``; send the targets to the robot's own
PD loop (the PD gains are the robot's, unchanged). ``cmd`` is in m/s and rad/s;
``Runner.rc(fx, fy, fw)`` turns 0..1 stick fractions into a command with the
``commands`` limits in deploy.yaml. After ``reset()`` the observation history starts
as in training (``history_init`` in deploy.yaml): ``standing`` = H-1 standing frames
(all zero, gravity [0, 0, -1]) then the first real frame; ``current`` = the first
frame repeated; ``zeros`` = H-1 zero frames. Run ``python runner.py``
for a timing self-test.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import yaml

DIMS = {"generated_commands": 3, "builtin_sensor": 3, "projected_gravity": 3, "base_ang_vel": 3,
        "joint_pos_rel_without_wheel": 16, "joint_pos_rel": 16, "joint_vel_rel": 16, "last_action": 16}


def _act(name, x):
    if name == "elu":
        return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
    if name == "relu":
        return np.maximum(x, 0)
    if name == "tanh":
        return np.tanh(x)
    if name == "leaky_relu":
        return np.where(x > 0, x, 0.01 * x)
    if name == "silu":
        return x / (1 + np.exp(-x))
    if name == "sigmoid":
        return 1 / (1 + np.exp(-x))
    if name == "softsign":
        return x / (1 + np.abs(x))
    if name == "mish":
        return x * np.tanh(np.log1p(np.exp(x)))
    return x


class Actor:
    def __init__(self, folder: Path):
        self.arch = json.loads((folder / "architecture.json").read_text(encoding="utf-8"))
        w = np.load(folder / "actor_weights.npz")
        self.W = [w[f"W{i}"] for i in range(len(self.arch["layers"]))]
        self.b = [w[f"b{i}"] for i in range(len(self.arch["layers"]))]
        self.norm = self.arch["normalizer"]
        if self.norm["type"] == "empirical":
            self.mean, self.std = w["obs_mean"], w["obs_std"]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.norm["type"] == "empirical":
            x = (x - self.mean) / (self.std + self.norm["eps"])
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = x @ W.T + b
            if i < len(self.W) - 1:
                x = _act(self.arch["activation"], x)
        return x


class Runner:
    def __init__(self, folder: str | Path = "."):
        folder = Path(folder)
        self.actor = Actor(folder)
        d = yaml.safe_load((folder / "deploy.yaml").read_text(encoding="utf-8"))
        self.deploy = d
        self.joint_names = list(d["joint_names"])
        n = len(self.joint_names)
        self.dt = float(d.get("policy_dt", 0.02))
        self.H = int(d.get("history_size", 1))
        self.history_init = d.get("history_init") or (
            "current" if d.get("history_backfill_first_frame", True) else "zeros")
        if self.history_init not in ("standing", "current", "zeros"):
            raise ValueError(f"unknown history_init {self.history_init!r}")
        self.raw_clip = float(d.get("raw_action_clip", 100.0))
        self.default = np.asarray(d.get("default_joint_pos", [0.0] * n), dtype=np.float32)
        self.wheel = np.array(["wheel" in j for j in self.joint_names])
        # observation terms, in deploy order
        self.terms = []
        obs = d.get("observations") or []
        items = list(obs.items()) if isinstance(obs, dict) else [(t.get("name", t.get("func")), t) for t in obs]
        for name, t in items:
            func = t.get("func", name)
            if func not in DIMS:
                raise ValueError(f"unknown observation term {name} ({func}); extend DIMS")
            lo, hi = (t.get("clip") or [-1e9, 1e9])
            self.terms.append({"name": name, "func": func, "dim": DIMS[func], "scale": float(t.get("scale", 1.0)),
                               "clip": (float(lo), float(hi)), "params": t.get("params") or {}})
        # action layout: groups in order; each joint is position or velocity
        order, kind, scale, lo, hi = [], [], [], [], []
        for g in (d.get("actions") or {}).values():
            sc = g.get("scale", 1.0)
            for i, j in enumerate(g["joint_names"]):
                order.append(j)
                kind.append(g["kind"])
                scale.append(sc[i] if isinstance(sc, list) else sc)
                c = (g.get("clip") or {}).get(j, [-np.inf, np.inf])
                lo.append(c[0])
                hi.append(c[1])
        self.a_idx = np.array([self.joint_names.index(j) for j in order])
        self.a_kind = np.array(kind)
        self.a_scale = np.array(scale, dtype=np.float32)
        self.a_lo, self.a_hi = np.array(lo, dtype=np.float32), np.array(hi, dtype=np.float32)
        c = d.get("commands") or {}
        self.limits = np.array([c.get("vx_max", 5.0), c.get("vy_max", 0.5), c.get("wz_max", 1.0)], dtype=np.float32)
        self.pose_cmd = np.zeros(3, dtype=np.float32)   # base_pose command (height/pitch/roll offsets), 0 = nominal
        self.reset()

    def rc(self, fx: float, fy: float = 0.0, fw: float = 0.0) -> np.ndarray:
        """Stick fractions (-1..1, forward 0..1) -> [vx, vy, wz] with the deploy.yaml limits."""
        return np.clip(np.array([fx, fy, fw], dtype=np.float32), -1, 1) * self.limits

    def reset(self):
        self.hist = None
        self.last_action = np.zeros(len(self.a_idx), dtype=np.float32)

    def _frame(self, cmd, ang_vel, gravity, q, dq) -> list[np.ndarray]:
        q_rel = np.asarray(q, dtype=np.float32) - self.default
        out = []
        for t in self.terms:
            f = t["func"]
            if f == "generated_commands":
                v = (self.pose_cmd if t["params"].get("command_name") == "base_pose"
                     else np.asarray(cmd, dtype=np.float32))
            elif f in ("builtin_sensor", "base_ang_vel"):
                v = np.asarray(ang_vel, dtype=np.float32)
            elif f == "projected_gravity":
                v = np.asarray(gravity, dtype=np.float32)
            elif f == "joint_pos_rel_without_wheel":
                v = np.where(self.wheel, 0.0, q_rel)
            elif f == "joint_pos_rel":
                v = q_rel
            elif f == "joint_vel_rel":
                v = np.asarray(dq, dtype=np.float32)
            else:  # last_action
                v = self.last_action
            out.append(np.clip(v * t["scale"], *t["clip"]).astype(np.float32))
        return out

    def standing_frame(self) -> list[np.ndarray]:
        """The nominal standing observation: every term 0, gravity straight down."""
        out = []
        for t in self.terms:
            v = np.zeros(t["dim"], dtype=np.float32)
            if t["func"] == "projected_gravity":
                v[2] = -1.0
            out.append(np.clip(v * t["scale"], *t["clip"]).astype(np.float32))
        return out

    def observation(self, cmd, ang_vel, gravity, q, dq) -> np.ndarray:
        frame = self._frame(cmd, ang_vel, gravity, q, dq)
        if self.hist is None:   # first frame after reset
            if self.history_init == "current":
                fill = frame
            elif self.history_init == "standing":
                fill = self.standing_frame()
            else:
                fill = [np.zeros_like(f) for f in frame]
            self.hist = [np.stack([f] * self.H) for f in fill]
        for i, f in enumerate(frame):
            self.hist[i] = np.concatenate([self.hist[i][1:], f[None]], axis=0)
        # term-major, oldest first
        return np.concatenate([h.reshape(-1) for h in self.hist])[None]

    def step(self, cmd, ang_vel, gravity, q, dq) -> dict:
        obs = self.observation(cmd, ang_vel, gravity, q, dq)
        a = np.clip(self.actor(obs)[0], -self.raw_clip, self.raw_clip)
        self.last_action = a.astype(np.float32)
        n = len(self.joint_names)
        pos = np.full(n, np.nan, dtype=np.float32)
        vel = np.full(n, np.nan, dtype=np.float32)
        tgt = a * self.a_scale
        p = self.a_kind == "position"
        pos[self.a_idx[p]] = self.default[self.a_idx[p]] + tgt[p]
        vel[self.a_idx[~p]] = np.clip(tgt[~p], self.a_lo[~p], self.a_hi[~p])
        return {"position": pos, "velocity": vel, "action": a, "obs": obs[0]}


if __name__ == "__main__":
    here = Path(__file__).parent
    r = Runner(here)
    n = len(r.joint_names)
    z3, zn = np.zeros(3), np.zeros(n)
    g = np.array([0.0, 0.0, -1.0])
    ts = []
    for _ in range(500):
        t0 = time.perf_counter()
        r.step(r.rc(0.5), z3, g, r.default, zn)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    print(f"obs {r.actor.arch['obs_dim']} -> act {r.actor.arch['act_dim']} at {1 / r.dt:.0f} Hz; "
          f"step p50 {ts[len(ts) // 2]:.3f} ms, p99 {ts[int(0.99 * len(ts))]:.3f} ms (budget {r.dt * 1e3:.0f} ms)")
