"""Section 4 Stress Axes Audit in real MuJoCo true-cylinder arena.

Sweeps:
  1. Supply Voltage Sag: 1.0x, 0.9x, 0.8x, 0.7x (scales sat, effort, and vnl)
  2. Command Latency: 0 ms, 20 ms, 40 ms, 60 ms (0..3 steps)
  3. Sensor Delay: 0 ms, 20 ms, 40 ms (0..2 steps)
  4. Overdrive Sprint: 3.5 m/s and 4.0 m/s at 0.85x voltage sag (logs v_x, wheel speed, v_sweep)

Usage:
  python stress_audit.py --policy ../release/stageA/final.pt
"""

from __future__ import annotations

import argparse
from collections import deque
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arena import LANES, SPAWN_X, build_arena
from controller import PolicyController


class StressController(PolicyController):
    """Extends PolicyController to simulate voltage sag, cmd latency, and sensor latency."""

    def __init__(self, model: mujoco.MjModel, policy_path: str,
                 v_supply: float = 1.0, cmd_delay: int = 0, obs_delay: int = 0):
        super().__init__(model, policy_path)
        self.v_supply = float(v_supply)
        self.cmd_delay = int(cmd_delay)
        self.obs_delay = int(obs_delay)

        # Scale DC motor limits by supply voltage factor
        self.sat_eff = self.sat * self.v_supply
        self.effort_eff = self.effort * self.v_supply
        self.vnl_eff = self.vnl * self.v_supply
        self.v_corner_eff = self.vnl_eff * (1.0 + self.effort_eff / self.sat_eff)

        # Latency queues
        self.cmd_queue = deque([self.targets.copy()] * (self.cmd_delay + 1), maxlen=self.cmd_delay + 1)
        self.obs_queue = deque(maxlen=self.obs_delay + 1)

    def policy_tick(self, data):
        # 1. Base frame observation
        rot, ang_b, _ = self.base_state(data)
        grav = rot.T @ np.array([0.0, 0.0, -1.0])
        q = data.qpos[self.qadr]
        dq = data.qvel[self.dadr]
        qrel = q - self.default
        qrel[[3, 7, 11, 15]] = 0.0
        frame = np.concatenate([
            self.cmd, ang_b * self.ang_scale, grav, qrel, dq * self.jvel_scale,
            self.last_action, np.zeros(3)
        ]).astype(np.float32)

        # 2. Sensor latency queue
        self.obs_queue.append(frame)
        obs_frame = self.obs_queue[0]

        if self.frames is None:
            self.frames = deque([obs_frame] * self.hist_len, maxlen=self.hist_len)
        else:
            self.frames.append(obs_frame)
        fm = np.stack(self.frames)

        parts, s = [], 0
        from controller import TERM_DIMS
        import torch
        for dim in TERM_DIMS:
            parts.append(fm[:, s:s + dim].reshape(-1))
            s += dim
        obs = torch.from_numpy(np.concatenate(parts))[None]
        with torch.no_grad():
            a = self.policy(obs)[0].numpy()
        if not np.all(np.isfinite(a)):
            a = np.zeros(16, dtype=np.float32)
        a = np.clip(a, -self.raw_clip, self.raw_clip).astype(np.float32)
        self.last_action = a
        raw = np.where(self.is_pos, self.default + a * self.scale, a * self.scale)
        computed_targets = np.clip(raw, self.lo, self.hi)

        # 3. Command delay queue
        self.cmd_queue.append(computed_targets)
        self.targets = self.cmd_queue[0]
        return a

    def apply_torques(self, data):
        q = data.qpos[self.qadr]
        dq = data.qvel[self.dadr]
        tau = np.where(self.is_pos, self.kp * (self.targets - q) - self.kd * dq, self.kd * (self.targets - dq))
        vc = np.clip(dq, -self.v_corner_eff, self.v_corner_eff)
        hi = np.minimum(self.sat_eff * (1.0 - vc / self.vnl_eff), self.effort_eff)
        lo = np.maximum(self.sat_eff * (-1.0 - vc / self.vnl_eff), -self.effort_eff)
        tau = np.clip(tau, lo, hi)
        data.ctrl[self.act] = tau
        return tau


def run_trial(arena, policy_path: str, lane: str = "flat", cmd_vx: float = 2.0,
              v_supply: float = 1.0, cmd_delay: int = 0, obs_delay: int = 0,
              mu: float = 1.0, crr: float = 0.0, secs: float = 8.0):
    m = arena.model
    d = mujoco.MjData(m)
    ctl = StressController(m, policy_path, v_supply=v_supply, cmd_delay=cmd_delay, obs_delay=obs_delay)

    # Friction & rolling resistance
    for g in ctl.wheel_geoms:
        m.geom_friction[g, 0] = mu

    ctl.spawn(d, SPAWN_X, LANES[lane])
    ctl.cmd = np.array([cmd_vx, 0.0, 0.0])

    n_steps = int(secs / m.opt.timestep)
    vx_list, wheel_speed_list = [], []
    fell = False

    wheel_dofs = ctl.dadr[[3, 7, 11, 15]]

    for i in range(n_steps):
        if i % ctl.decimation == 0:
            rot, _, lin = ctl.base_state(d)
            if d.time >= 2.5:
                vx_list.append(lin[0])
                # Pure wheel rim speed r_w * omega_w
                w_dq = d.qvel[wheel_dofs]
                wheel_speed_list.append(float(np.mean(w_dq) * 0.086))
            if rot[2, 2] < np.cos(np.radians(70)):
                fell = True
                break
            ctl.policy_tick(d)

        d.qfrc_applied[wheel_dofs] = 0
        if crr > 0:
            normal = np.zeros(4)
            force = np.zeros(6)
            for k in range(d.ncon):
                c = d.contact[k]
                for j, g in enumerate(ctl.wheel_geoms):
                    if c.geom1 == g or c.geom2 == g:
                        mujoco.mj_contactForce(m, d, k, force)
                        normal[j] += abs(force[0])
            d.qfrc_applied[wheel_dofs] = -crr * 0.086 * normal * np.tanh(d.qvel[wheel_dofs])

        ctl.apply_torques(d)
        mujoco.mj_step(m, d)

    mean_vx = float(np.mean(vx_list)) if vx_list else float("nan")
    mean_wheel_v = float(np.mean(wheel_speed_list)) if wheel_speed_list else float("nan")
    v_sweep = mean_vx - mean_wheel_v
    dist = float(d.qpos[0] - SPAWN_X)

    return {
        "fell": fell,
        "vx": mean_vx,
        "wheel_v": mean_wheel_v,
        "v_sweep": v_sweep,
        "dist": dist,
        "time": d.time,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="../release/stageA/final.pt")
    args = p.parse_args()

    arena = build_arena()
    print("=" * 70)
    print(f"SECTION 4 STRESS AXES AUDIT: {args.policy}")
    print("=" * 70)

    # 1. Voltage sag sweep
    print("\n[Axis 1] Supply Voltage Sag Sweep (nominal flat, cmd vx = 2.5 m/s):")
    for vs in (1.0, 0.9, 0.8, 0.7):
        res = run_trial(arena, args.policy, cmd_vx=2.5, v_supply=vs)
        status = "FELL" if res["fell"] else f"PASS ({res['vx']:.2f} m/s, dist {res['dist']:.1f} m)"
        print(f"  Voltage {vs * 100:3.0f}% ({vs * 48.0:.1f} V) -> {status}")

    # 2. Command Delay Sweep
    print("\n[Axis 2] Command Delay Latency Sweep (nominal flat, cmd vx = 2.0 m/s):")
    for delay in (0, 1, 2, 3):
        res = run_trial(arena, args.policy, cmd_vx=2.0, cmd_delay=delay)
        status = "FELL" if res["fell"] else f"PASS ({res['vx']:.2f} m/s)"
        print(f"  Command delay {delay * 20:2d} ms ({delay} steps) -> {status}")

    # 3. Sensor Delay Sweep
    print("\n[Axis 3] Observation Sensor Latency Sweep (nominal flat, cmd vx = 2.0 m/s):")
    for delay in (0, 1, 2):
        res = run_trial(arena, args.policy, cmd_vx=2.0, obs_delay=delay)
        status = "FELL" if res["fell"] else f"PASS ({res['vx']:.2f} m/s)"
        print(f"  Sensor delay  {delay * 20:2d} ms ({delay} steps) -> {status}")

    # 4. Overdrive Sprint & Active Skating Audit (Flat & Grass with 0.85x voltage sag)
    print("\n[Axis 4] Overdrive High-Speed Sprint Audit (0.85x voltage sag, 40.8 V):")
    for lane, mu, crr in (("flat", 1.0, 0.0), ("field", 0.4, 0.06)):
        for cmd_v in (3.0, 3.5, 4.0):
            res = run_trial(arena, args.policy, lane=lane, cmd_vx=cmd_v,
                            v_supply=0.85, mu=mu, crr=crr, secs=8.0)
            if res["fell"]:
                print(f"  {lane:5s} cmd {cmd_v:.1f} m/s -> FELL @ {res['time']:.1f} s")
            else:
                print(f"  {lane:5s} cmd {cmd_v:.1f} m/s -> vx: {res['vx']:.2f} m/s | "
                      f"wheel_rim: {res['wheel_v']:.2f} m/s | v_sweep: {res['v_sweep']:+.2f} m/s | "
                      f"dist: {res['dist']:.1f} m")


if __name__ == "__main__":
    main()
