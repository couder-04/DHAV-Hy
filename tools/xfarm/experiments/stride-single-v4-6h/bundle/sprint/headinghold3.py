#!/usr/bin/env python3
"""Wrap a policy with a small heading tracker and a stop ramp: integrates the gyro in the observation, trims the wheels, and lowers a dropped forward command gradually.

This policy file has MEMORY: one number, the heading since the dash began. It is not stateless. It resets itself when
the forward command is low, when a yaw command is given, or when the observation history is a fresh reset.
Trim only ever slows wheels, so it never pushes past the wheel limiter. 600 in, 16 out.

    python headinghold.py in.pt out.pt --k 20 --v_on 4.02
"""
import argparse

import torch


class HeadingHold(torch.nn.Module):
    yaw: float
    v_eff: float

    def __init__(self, pol, k: float, kw: float, v_on: float, decel: float, ang_scale: float = 0.25, wheel_scale: float = 5.0, dt: float = 0.02):
        super().__init__()
        self.pol = pol
        self.k, self.kw, self.v_on = float(k), float(kw), float(v_on)
        self.ang_scale, self.wheel_scale, self.dt = float(ang_scale), float(wheel_scale), float(dt)
        self.yaw = 0.0
        self.v_eff = 0.0
        self.decel = float(decel)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.shape[0] != 1:                   # batches share no heading, so they get the plain policy
            return self.pol(obs)
        vx, wz_cmd = float(obs[0, 27]), float(obs[0, 29])
        fresh = bool(torch.all(obs[0, 250:378] == obs[0, 266:394]).item())   # nine older joint velocity frames equal: a new episode
        step = self.decel * self.dt
        self.v_eff = vx if (fresh or vx >= self.v_eff or self.v_eff <= self.v_on) else max(vx, self.v_eff - step)
        if self.v_eff > vx:                     # a stop: the network sees the command fall at decel m/s^2
            obs = obs.clone()
            for i in range(10):
                obs[0, 3 * i] = self.v_eff + step * float(9 - i)
            vx = self.v_eff
        if vx < self.v_on or abs(wz_cmd) > 0.05 or fresh:
            self.yaw = 0.0
            return self.pol(obs)
        self.yaw = max(-0.6, min(0.6, self.yaw + float(obs[0, 59]) / self.ang_scale * self.dt))
        o = obs
        if self.kw > 0.0:
            o = obs.clone()
            o[:, 2:30:3] = max(-0.5, min(0.5, -self.kw * self.yaw))
        a = self.pol(o).clone()
        d = self.k * abs(self.yaw) / self.wheel_scale
        side = [7, 15] if self.yaw > 0.0 else [3, 11]    # turned left: slow the right side, and the reverse
        for j in side:
            a[0, j] = a[0, j] - d
        return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--k", type=float, default=20.0, help="rad/s of wheel slow-down per rad of heading error")
    ap.add_argument("--kw", type=float, default=0.0, help="yaw command per rad of heading error, for policies trained to steer")
    ap.add_argument("--v_on", type=float, default=4.02)
    ap.add_argument("--decel", type=float, default=4.0, help="m/s^2 the command falls at after a stop")
    a = ap.parse_args()
    pol = torch.jit.load(a.src, map_location="cpu").eval()
    m = torch.jit.script(HeadingHold(pol, a.k, a.kw, a.v_on, a.decel))
    m.eval()
    x = torch.zeros(1, 600)
    assert m(x).shape == (1, 16) and torch.allclose(m(x), pol(x))
    m = torch.jit.script(HeadingHold(pol, a.k, a.kw, a.v_on, a.decel))
    m.eval()
    m.save(a.dst)
    print("saved", a.dst)


if __name__ == "__main__":
    main()
