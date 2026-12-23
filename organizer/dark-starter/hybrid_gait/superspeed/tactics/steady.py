#!/usr/bin/env python3
"""Outer command stage ("steady") around a finished combined policy (stair switch -> lateral switch -> afterburner).

Everything stays inside one TorchScript file and uses only the standard observation; the inner policy sees the
shaped command in all six command frames of its input. Per policy step (0.02 s), on the newest stick command:

  1. wz dead band: |wz| < wz_db -> 0 (stick noise), so the heading hold below can engage.
  2. vy cut: with a forward command above vy_cut_vx, vy -> 0. Neither the base nor the sprint net can strafe; a small
     sideways leak on the forward stick (>= 0.10) used to block / drop the sprint, and it is the lateral net's job
     only at low speed (the lateral switch takes over below 2 m/s anyway).
  3. Heading hold (for every net, through stops too): while the driver does not steer and the robot is moving or
     was commanded to move in the last hold_s seconds, integrate the world yaw rate (gyro + gravity, same formula as
     the base net's own hold) into psi and command wz = clamp(-k psi - ki int(psi), +-lim). lim is lim_low at low
     forward command (or once the wheels roll slower than v_wheel_full) so
     the correction never wakes the lateral net (it engages above |wz| 0.15 below 0.5 m/s, wheels below 1.5 m/s).
     Steering resets psi (the new heading is kept). The base net's own hold is switched off in the build
     (router param base_yaw_off) so there is one loop.
  4. Launch limit after lateral / spin: when the last lat_s seconds held a lateral-style command (strafe below
     2 m/s or a turn below 0.5 m/s), the forward command rises from vx_jump at acc m/s^2 instead of jumping (the
     lateral net hands back with the body still sliding sideways; a full-stick jump there gave 29 deg roll).

    python tactics/steady.py --inner build/combined --out build/final --params '{"k": 2.0}'
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
CHECK = os.environ.get("EXPORT_CHECK")          # optional: path to the exporter's --check script (private package)
DEFAULTS = dict(wz_db=0.05, vy_cut_vx=2.0, k=2.0, ki=0.5, lim=0.3, lim_low=0.12, low_vx=0.5, hold_s=3.0,
                lat_s=1.0, acc=3.0, vx_jump=1.0, dt=0.02, heading=1, launch_limit=1, vy_cut=1,
                v_wheel_full=1.5, i_reset_stop=1, stand_hold=1, stand_s=0.5, stand_v=0.5, stand_fade=0.1, v_est_full=1.0)


class Steady(nn.Module):
    def __init__(self, inner, p: dict):
        super().__init__()
        self.inner = inner
        self.wz_db = float(p["wz_db"])
        self.vy_cut_vx = float(p["vy_cut_vx"])
        self.k = float(p["k"])
        self.ki = float(p["ki"])
        self.lim = float(p["lim"])
        self.lim_low = float(p["lim_low"])
        self.low_vx = float(p["low_vx"])
        self.hold_ticks = float(p["hold_s"]) / float(p["dt"])
        self.lat_ticks = float(p["lat_s"]) / float(p["dt"])
        self.acc_dv = float(p["acc"]) * float(p["dt"])
        self.vx_jump = float(p["vx_jump"])
        self.dt = float(p["dt"])
        self.heading = bool(int(p["heading"]))
        self.launch_limit = bool(int(p["launch_limit"]))
        self.vy_cut = bool(int(p["vy_cut"]))
        self.v_wheel_full = float(p["v_wheel_full"])     # full correction limit while the wheels still roll this fast
        # on a stop command the integral (the cruise yaw bias) is dropped: it pushed the wrong way while braking
        self.i_reset_stop = bool(int(p["i_reset_stop"]))
        # standstill wheel hold: stick at zero for stand_s and wheels slower than stand_v m/s -> fade the wheel
        # velocity targets to 0 (wheels brake). The nets leave ~1.5-2 rad/s uneven wheel targets at rest, which made
        # the robot creep round by 10-15 deg after every stop. Released at once when any command comes.
        self.stand_hold = bool(int(p["stand_hold"]))
        self.stand_ticks = float(p["stand_s"]) / float(p["dt"])
        self.stand_v = float(p["stand_v"])
        self.stand_fade = float(p["stand_fade"])
        self.v_est_full = float(p["v_est_full"])         # full correction limit while the leg-kinematic speed is above
        self.register_buffer("q_def_t", torch.tensor([0.65, 0.65, 0.87, 0.87]))
        self.register_buffer("q_def_c", torch.tensor([-1.44, -1.44, -1.37528, -1.37528]))
        self.register_buffer("idx_t", torch.tensor([1, 5, 9, 13], dtype=torch.long))
        self.register_buffer("idx_c", torch.tensor([2, 6, 10, 14], dtype=torch.long))
        self.register_buffer("idx_w", torch.tensor([3, 7, 11, 15], dtype=torch.long))
        self.register_buffer("v_est", torch.zeros(1))
        self.register_buffer("cmd_hist", torch.zeros(6, 3))
        self.register_buffer("primed", torch.zeros(1))
        self.register_buffer("psi", torch.zeros(1))
        self.register_buffer("psi_i", torch.zeros(1))
        self.register_buffer("move_t", torch.zeros(1))
        self.register_buffer("lat_t", torch.zeros(1))
        self.register_buffer("ramping", torch.zeros(1))
        self.register_buffer("vx_prev", torch.zeros(1))
        self.register_buffer("wz_out", torch.zeros(1))       # debug: last yaw command written
        self.register_buffer("still_t", torch.zeros(1))
        self.register_buffer("w_hold", torch.zeros(1))
        self.register_buffer("wheel_mask", torch.tensor([0.0, 0.0, 0.0, 1.0] * 4))

    @torch.jit.export
    def reset(self):
        self.inner.reset()
        self._reset_state()

    def _reset_state(self):
        self.cmd_hist.zero_()
        self.primed.zero_()
        self.psi.zero_()
        self.psi_i.zero_()
        self.move_t.zero_()
        self.lat_t.zero_()
        self.ramping.zero_()
        self.vx_prev.zero_()
        self.wz_out.zero_()
        self.still_t.zero_()
        self.w_hold.zero_()
        self.v_est.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        aprev = obs[0, 326:342]
        if bool(aprev.abs().max() < 1e-6):                 # new episode without reset(): start clean
            self._reset_state()
        vx = float(obs[0, 15])
        vy = float(obs[0, 16])
        wz = float(obs[0, 17])
        ang_w = 4.0 * obs[0, 33:36]
        g = obs[0, 51:54]
        # blind forward speed (same leg kinematics as the router), EMA 0.5 s
        qrel = obs[0, 134:150]
        dq = 20.0 * obs[0, 230:246]
        qt = self.q_def_t + qrel.index_select(0, self.idx_t)
        qc = self.q_def_c + qrel.index_select(0, self.idx_c)
        dqt = dq.index_select(0, self.idx_t)
        dqc = dq.index_select(0, self.idx_c)
        v_leg = (0.086 * dq.index_select(0, self.idx_w) + 0.25 * torch.cos(qt) * dqt
                 + 0.22088353 * torch.cos(qt + qc) * (dqt + dqc))
        self.v_est.mul_(0.96).add_(0.04 * v_leg.max())

        if abs(wz) < self.wz_db:
            wz = 0.0
        if self.vy_cut and vx > self.vy_cut_vx:
            vy = 0.0

        # lateral-style command in the last lat_s seconds -> limited forward launch
        if (abs(vy) > 0.15 and abs(vx) < 2.0) or (abs(wz) > 0.15 and abs(vx) < 0.5):
            self.lat_t.fill_(self.lat_ticks)
            self.ramping.fill_(1.0)
        elif self.lat_t[0] > 0.0:
            self.lat_t.sub_(1.0)
        if self.launch_limit and self.ramping[0] > 0.5 and vx > float(self.vx_prev[0]):
            lim_vx = max(float(self.vx_prev[0]) + self.acc_dv, self.vx_jump)
            if vx > lim_vx:
                vx = lim_vx
            elif self.lat_t[0] <= 0.0:
                self.ramping.zero_()
        elif vx <= float(self.vx_prev[0]) and self.lat_t[0] <= 0.0:
            self.ramping.zero_()
        self.vx_prev.fill_(vx)

        # heading hold
        if abs(vx) > 0.2 or abs(vy) > 0.1:
            self.move_t.fill_(self.hold_ticks)
        elif self.move_t[0] > 0.0:
            self.move_t.sub_(1.0)
        if self.heading and wz == 0.0 and self.move_t[0] > 0.0:
            rate = -(ang_w[1] * g[1] + ang_w[2] * g[2]) / torch.clamp(g[1] * g[1] + g[2] * g[2], min=0.25)
            self.psi.add_(rate * self.dt)
            if self.i_reset_stop and abs(vx) < self.low_vx and abs(vy) < 0.1:
                self.psi_i.zero_()
            elif self.ki > 0.0:
                self.psi_i.copy_(torch.clamp(self.psi_i + self.psi * self.dt, -self.lim / self.ki, self.lim / self.ki))
            dqw = obs[0, 230:246].reshape(4, 4)[:, 3] / 0.05
            v_wheel = float(0.086 * dqw.abs().mean())
            fast = abs(vx) >= self.low_vx or v_wheel > self.v_wheel_full or float(self.v_est[0]) > self.v_est_full
            lim = self.lim if fast else self.lim_low
            wz = float(torch.clamp(-self.k * self.psi - self.ki * self.psi_i, -lim, lim)[0])
        else:
            self.psi.zero_()
            self.psi_i.zero_()
        self.wz_out.fill_(wz)

        c = torch.tensor([vx, vy, wz], dtype=obs.dtype)
        if self.primed[0] < 0.5:
            self.cmd_hist.copy_(obs[0, 0:18].reshape(6, 3))
            self.primed.fill_(1.0)
        self.cmd_hist.copy_(torch.cat([self.cmd_hist[1:], c.reshape(1, 3)], 0))
        x = obs.clone()
        x[0, 0:18] = self.cmd_hist.reshape(-1)
        a = self.inner(x)

        dqw = obs[0, 230:246].reshape(4, 4)[:, 3] / 0.05
        v_wh = float(0.086 * dqw.abs().mean())
        user_zero = abs(float(obs[0, 15])) < 0.05 and abs(float(obs[0, 16])) < 0.05 and abs(float(obs[0, 17])) < self.wz_db
        if self.stand_hold and user_zero and v_wh < self.stand_v:
            self.still_t.add_(1.0)
        else:
            self.still_t.zero_()
        if bool(self.still_t[0] >= self.stand_ticks):
            self.w_hold.copy_(torch.clamp(self.w_hold + self.stand_fade, max=1.0))
        else:
            self.w_hold.zero_()
        return a * (1.0 - self.w_hold * self.wheel_mask)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inner", required=True, help="dir with the combined final.pt, deploy.yaml, agent.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--params", default="{}")
    a = ap.parse_args()
    p = dict(DEFAULTS)
    extra = json.loads(a.params)
    bad = set(extra) - set(p)
    if bad:
        raise SystemExit(f"unknown params {sorted(bad)}")
    p.update(extra)
    src, out = Path(a.inner).resolve(), Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    inner = torch.jit.load(str(src / "final.pt"), map_location="cpu")
    m = torch.jit.script(Steady(inner, p))
    tmp = out / "final_raw.pt"
    m.save(str(tmp))
    # same hygiene as the other builders: neutral package names, no debug pickles
    sys.path.insert(0, str(HERE))
    from lateral_switch import neutralize
    neutralize(str(tmp), str(out / "final.pt"))
    tmp.unlink()
    for f in ("deploy.yaml", "agent.yaml"):
        if (src / f).is_file():
            shutil.copy2(src / f, out / f)
    (out / "steady_params.json").write_text(json.dumps(p, indent=1))
    if CHECK:
        subprocess.run([sys.executable, CHECK, "--check", str(out / "final.pt")], check=True)
    print("[ok] steady policy at:", out / "final.pt")


if __name__ == "__main__":
    main()
