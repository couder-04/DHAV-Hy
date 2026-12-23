"""xfarm 3.0: deploy wrapper - put the governor and the gait clock INSIDE the exported policy.

Whatever the evaluator, the starter kit or the real robot runs is the exported TorchScript and
its deploy.yaml; anything a training env adds outside the network (an action-side CPG, a speed
governor) is lost at deploy. ``wrap`` builds a TorchScript module around any exported policy:

  governor (straight commands only: |vy cmd| < 0.08 and |wz cmd| < 0.08)
    pair      left/right wheel targets averaged per axle (straight line, less yaw drift)
    slew      |d target| <= a_max / R x dt per step, from the previous action in the observation
              history (stateless: the start-up torque spike is the suite gate's #1 failure)
    cap       |wheel target| <= w_cap rad/s; with the v1.2.2 motor curve (no-load 45 rad/s) the
              cruise torque stays under the gate's 80 % up to about 40 rad/s
    slope     |wheel target| <= w_slope rad/s while projected gravity g_x < gx_up (uphill)
  cpg (diagonal trot, the team's RMA4 action prior, opt-in)
    phi = 2 pi f t + offset (FL = RR = 0, FR = RL = pi), f = clip(f0 + kf (c - v0), f_min, f_max)
    thigh += g a_t sin(phi) / scale, calf += g a_c sin(phi + lag) / scale
    g = clip((c - v_on) / (v_off - v_on), 0, 1); t counts policy steps (``reset()`` zeroes it)

Indices into the observation come from the policy's deploy.yaml (term order, history size,
term-major oldest-first layout), so 6-frame (360) and 10-frame (600) policies both work.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

OBS_DIMS = {"velocity_commands": 3, "base_ang_vel": 3, "projected_gravity": 3, "joint_pos_rel": 16,
            "joint_vel_rel": 16, "last_action": 16, "pose_commands": 3}
WHEEL_RADIUS_M = 0.086
GOVERNOR = {"enabled": True, "pair": False, "w_cap": 38.5, "a_max": 1.6, "w_slope": 17.5, "gx_up": -0.32}
CPG = {"enabled": False, "f0": 1.5, "kf": 0.4, "f_min": 1.5, "f_max": 4.0, "v0": 3.0, "v_on": 3.0, "v_off": 3.6,
       "amp_thigh": 0.15, "amp_thigh_k": 0.10, "amp_thigh_max": 0.50, "amp_calf": 0.10, "amp_calf_k": 0.08,
       "amp_calf_max": 0.35, "calf_lag": 0.20}


def newest_index(order, history: int, term: str, i: int) -> int:
    """Index of component ``i`` of ``term`` in the newest frame (term-major, oldest first)."""
    start = 0
    for name in order:
        d = OBS_DIMS[name]
        if name == term:
            return start + (history - 1) * d + i
        start += d * history
    raise KeyError(term)


def _module(inner, idx: dict, gov: dict, cpg: dict, scale: list, dt: float):
    import torch
    from torch import nn

    class Wrapped(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = inner
            self.i_cmd = idx["cmd"]
            self.i_gx = idx["gx"]
            self.i_prev = idx["prev_wheel"]
            self.register_buffer("t", torch.zeros(1))
            ws = scale[3]
            self.gov_on = bool(gov["enabled"])
            self.pair = bool(gov["pair"])
            self.max_w = float(gov["w_cap"]) / ws
            self.max_dw = float(gov["a_max"]) / (WHEEL_RADIUS_M * ws) * dt
            self.slope_w = float(gov["w_slope"]) / ws
            self.gx_up = float(gov["gx_up"])
            self.cpg_on = bool(cpg["enabled"])
            self.c = {k: float(v) for k, v in cpg.items() if k != "enabled"}
            self.s_thigh = float(scale[1])
            self.s_calf = float(scale[2])
            self.dt = float(dt)

        @torch.jit.export
        def reset(self):
            self.t.zero_()

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            a = self.inner(obs)
            out = a.clone()
            vx = obs[:, self.i_cmd]
            vy = obs[:, self.i_cmd + 1]
            wz = obs[:, self.i_cmd + 2]
            if self.cpg_on:
                c = self.c
                g = torch.clamp((vx - c["v_on"]) / max(c["v_off"] - c["v_on"], 1e-6), 0.0, 1.0)
                f = torch.clamp(c["f0"] + c["kf"] * (vx - c["v0"]), c["f_min"], c["f_max"])
                vt = torch.clamp(vx - 3.0, min=0.0)
                a_t = torch.clamp(c["amp_thigh"] + c["amp_thigh_k"] * vt, 0.0, c["amp_thigh_max"])
                a_c = torch.clamp(c["amp_calf"] + c["amp_calf_k"] * vt, 0.0, c["amp_calf_max"])
                for leg in range(4):
                    off = 0.0 if (leg == 0 or leg == 3) else math.pi
                    phi = 2.0 * math.pi * f * self.t + off
                    out[:, 4 * leg + 1] = out[:, 4 * leg + 1] + g * a_t * torch.sin(phi) / self.s_thigh
                    out[:, 4 * leg + 2] = out[:, 4 * leg + 2] + g * a_c * torch.sin(phi + c["calf_lag"]) / self.s_calf
            if self.gov_on:
                straight = (vy.abs() < 0.08) & (wz.abs() < 0.08)
                w = a[:, 3::4]                                     # FL, FR, RL, RR wheel actions
                if self.pair:
                    front = 0.5 * (w[:, 0] + w[:, 1])
                    rear = 0.5 * (w[:, 2] + w[:, 3])
                    w = torch.stack([front, front, rear, rear], dim=1)
                prev = obs[:, self.i_prev:self.i_prev + 13:4]       # previous wheel actions
                w = torch.clamp(w, -self.max_w, self.max_w)
                w = prev + torch.clamp(w - prev, -self.max_dw, self.max_dw)
                uphill = (obs[:, self.i_gx] < self.gx_up).unsqueeze(1)
                w = torch.where(uphill, torch.clamp(w, -self.slope_w, self.slope_w), w)
                out[:, 3::4] = torch.where(straight.unsqueeze(1), w, a[:, 3::4])
            self.t += self.dt
            return out

    return Wrapped()


def wrap(policy: str, out_dir: str, governor: dict | None = None, cpg: dict | None = None) -> dict:
    """Wrap ``policy`` (folder with policy.pt + deploy.yaml) into ``out_dir``; returns the settings."""
    import torch
    from envsuite.contract import Contract
    src = Path(policy)
    dep = src / "deploy.yaml" if src.is_dir() else src.parent / "deploy.yaml"
    pt = src / "policy.pt" if src.is_dir() else src
    c = Contract.from_deploy_yaml(str(dep))
    if list(c.action_joint_order) != list(c.joint_names):
        raise ValueError("deploy_wrap expects the action order to equal the joint order")
    order, hist = tuple(c.obs_order), int(c.history_size)
    idx = {"cmd": newest_index(order, hist, "velocity_commands", 0),
           "gx": newest_index(order, hist, "projected_gravity", 0),
           "prev_wheel": newest_index(order, hist, "last_action", 3)}
    gov = {**GOVERNOR, **(governor or {})}
    cp = {**CPG, **(cpg or {})}
    inner = torch.jit.load(str(pt), map_location="cpu")
    mod = torch.jit.script(_module(inner, idx, gov, cp, [float(x) for x in c.action_scale[:4]], float(c.policy_dt)))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mod.save(str(out / "policy.pt"))
    shutil.copy(dep, out / "deploy.yaml")
    info = {"source": str(src), "history": hist, "num_obs": int(c.num_obs), "index": idx,
            "governor": gov, "cpg": cp}
    (out / "wrap.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="wrap an exported policy with the governor / CPG")
    ap.add_argument("policy")
    ap.add_argument("out")
    ap.add_argument("--governor", default="{}", help='JSON overrides, e.g. {"w_cap": 39.0}; {"enabled": false} off')
    ap.add_argument("--cpg", default="{}", help='JSON overrides, e.g. {"enabled": true}')
    a = ap.parse_args(argv)
    print(json.dumps(wrap(a.policy, a.out, json.loads(a.governor), json.loads(a.cpg)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
