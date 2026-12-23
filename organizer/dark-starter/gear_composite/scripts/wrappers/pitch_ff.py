#!/usr/bin/env python3
"""Pitch-levelling action offsets for launch (wrapper around a full composite).

The nets lean nose-down 9-13 deg for ~0.5-2 s when launching from standstill (worse with a payload). This wrapper adds
leg-length offsets proportional to body pitch: front legs and rear legs get opposite offsets on thigh and calf actions.
  p      = body pitch estimate from projected gravity (newest frame, obs 51 = g_x), p = asin(clamp(-g_x * sgn_g))
  e      = p - deadband (only the part beyond the deadband), active while forward speed < v_max (wheel-rim estimate)
  off    = clamp(k * e, -lim, lim)
  action[front thigh] += t_sign * off, action[front calf] += c_sign * off, rear legs get the negated offsets.
Signs are measured, not assumed: use --const to apply a constant offset (no feedback) and read the static pitch change.

    python pitch_ff.py IN_DIR OUT_DIR --k 2.0 --lim 0.4 --db 0.05 --t_sign 1 --c_sign -1 [--sgn_g 1] [--const 0]
"""
import argparse
import os
import shutil

import torch
from torch import nn


class PitchFF(nn.Module):
    def __init__(self, inner, k: float, lim: float, db: float, t_sign: float, c_sign: float, sgn_g: float,
                 v_max: float, const: float, r_wheel: float = 0.086, kd: float = 0.0):
        super().__init__()
        self.inner = inner
        self.k: float = float(k)
        self.lim: float = float(lim)
        self.db: float = float(db)
        self.t_sign: float = float(t_sign)
        self.c_sign: float = float(c_sign)
        self.sgn_g: float = float(sgn_g)
        self.v_max: float = float(v_max)
        self.const: float = float(const)
        self.r_wheel: float = float(r_wheel)
        self.kd: float = float(kd)   # pitch-rate gain (gyro y, obs 34 / 0.25), acts on positive (nose-down) rates

    @torch.jit.export
    def reset(self):
        self.inner.reset()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        out = self.inner(obs).reshape(1, 16).clone()
        x = obs.reshape(1, 360)
        gx = float(x[0, 51]) * self.sgn_g
        p = float(torch.asin(torch.clamp(torch.tensor(-gx), -1.0, 1.0)))
        wv = x[0, 230:246] / 0.05
        sp = abs(float((wv[3] + wv[7] + wv[11] + wv[15]) * 0.25)) * self.r_wheel
        off = self.const
        if self.const == 0.0 and sp < self.v_max:
            e = 0.0
            if p > self.db:
                e = p - self.db
            elif p < -self.db:
                e = p + self.db
            wy = float(x[0, 34]) / 0.25
            off = max(-self.lim, min(self.lim, self.k * e + self.kd * wy))
        if off != 0.0:
            for leg in range(4):
                s = 1.0 if leg < 2 else -1.0
                out[0, leg * 4 + 1] = out[0, leg * 4 + 1] + s * self.t_sign * off
                out[0, leg * 4 + 2] = out[0, leg * 4 + 2] + s * self.c_sign * off
        if obs.dim() == 1:
            return out.reshape(16)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--k", type=float, default=2.0); ap.add_argument("--lim", type=float, default=0.4)
    ap.add_argument("--db", type=float, default=0.05); ap.add_argument("--t_sign", type=float, default=1.0)
    ap.add_argument("--c_sign", type=float, default=-1.0); ap.add_argument("--sgn_g", type=float, default=1.0)
    ap.add_argument("--v_max", type=float, default=6.0); ap.add_argument("--const", type=float, default=0.0); ap.add_argument("--kd", type=float, default=0.0)
    a = ap.parse_args()
    inner = torch.jit.load(os.path.join(a.inp, "final.pt"))
    m = torch.jit.script(PitchFF(inner, a.k, a.lim, a.db, a.t_sign, a.c_sign, a.sgn_g, a.v_max, a.const, 0.086, a.kd))
    os.makedirs(a.out, exist_ok=True)
    m.save(os.path.join(a.out, "final.pt"))
    shutil.copy(os.path.join(a.inp, "deploy.yaml"), os.path.join(a.out, "deploy.yaml"))
    m.reset(); x = torch.zeros(360); x[246:342] = 0.01; x[53] = -1.0
    print("ok", tuple(m(x).shape))


if __name__ == "__main__":
    main()
