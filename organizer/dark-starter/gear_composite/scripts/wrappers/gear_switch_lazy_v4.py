#!/usr/bin/env python3
"""Lazy active-only roll-to-mid gear switcher v3.

Fixes vs v2:
- Adds external learned-speed buffer `vh_ext` (populated each step by LaunchPulse).
- Requires `abs(vh_ext) < vh_dn_max` (default 3.0 m/s) before early `done_hold` can
  downshift mid -> roll (bypassed only on `b_hold >= brake_hold_n` timeout),
  preventing premature mid -> roll downshifts at high speed during free-stick braking.
"""
import argparse
import os
import shutil

import torch
from torch import nn

DT = 0.02


class WithReset(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    @torch.jit.export
    def reset(self):
        pass

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.inner(obs)


class GearSwitchLazy(nn.Module):
    def __init__(
        self,
        roll: nn.Module,
        mid: nn.Module,
        v_up: float = 3.2,
        v_dn: float = 2.8,
        n_up: int = 3,
        fade: int = 10,
        thr: float = 0.210,
        settle_s: float = 1.0,
        tau_s: float = 0.4,
        brake_hold_s: float = 1.2,
        brake_min_s: float = 0.35,
        brake_quiet_s: float = 0.20,
        hold_wx: float = 1.2,
        hold_wy: float = 1.2,
        hold_gx: float = 0.14,
        hold_gy: float = 0.14,
        vh_dn_max: float = 3.0,
    ):
        super().__init__()
        self.roll = roll
        self.mid = mid
        self.v_up: float = float(v_up)
        self.v_dn: float = float(v_dn)
        self.n_up: float = float(n_up)
        self.step_w: float = 1.0 / float(max(1, int(fade)))
        self.thr: float = float(thr)
        self.settle_n: float = float(settle_s) / DT
        self.alpha: float = DT / (float(tau_s) + DT)
        self.brake_hold_n: float = float(brake_hold_s) / DT
        self.brake_min_n: float = float(brake_min_s) / DT
        self.brake_quiet_n: float = float(brake_quiet_s) / DT
        self.hold_wx: float = float(hold_wx)
        self.hold_wy: float = float(hold_wy)
        self.hold_gx: float = float(hold_gx)
        self.hold_gy: float = float(hold_gy)
        self.vh_dn_max: float = float(vh_dn_max)

        self.register_buffer("hist_r", torch.zeros(6, 16))
        self.register_buffer("hist_m", torch.zeros(6, 16))
        self.register_buffer("primed", torch.zeros(1))
        self.register_buffer("cnt", torch.zeros(1))
        self.register_buffer("w", torch.zeros(1))
        self.register_buffer("still", torch.zeros(1))
        self.register_buffer("e", torch.zeros(1))
        self.register_buffer("heavy", torch.zeros(1))
        self.register_buffer("b_hold", torch.zeros(1))
        self.register_buffer("b_quiet", torch.zeros(1))
        self.register_buffer("b_done", torch.zeros(1))
        self.register_buffer("vh_ext", torch.zeros(1))

    @torch.jit.export
    def reset(self):
        self.roll.reset()
        self.mid.reset()
        self.hist_r.zero_()
        self.hist_m.zero_()
        self.primed.zero_()
        self.cnt.zero_()
        self.w.zero_()
        self.still.zero_()
        self.e.zero_()
        self.heavy.zero_()
        self.b_hold.zero_()
        self.b_quiet.zero_()
        self.b_done.zero_()
        self.vh_ext.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.reshape(1, 360)
        if bool(x[0, 326:342].abs().max() < 1e-6):
            self.reset()
        if self.primed[0] < 0.5:
            la = x[0, 246:342].reshape(6, 16)
            self.hist_r.copy_(la)
            self.hist_m.copy_(la)
            self.primed.fill_(1.0)

        cmd = x[0, 15:18]
        wv = x[0, 230:246] / 0.05
        wheels = torch.stack((wv[3], wv[7], wv[11], wv[15])).abs().max()
        if bool(cmd.abs().max() < 0.05) and bool(wheels < 1.0):
            self.still.add_(1.0)
        else:
            self.still.zero_()
        if bool(self.still[0] >= self.settle_n):
            qr = x[0, 134:150]
            a_real = x[0, 326:342]
            e_now = (
                (0.25 * a_real[2] - qr[2])
                + (0.25 * a_real[6] - qr[6])
                + (0.25 * a_real[10] - qr[10])
                + (0.25 * a_real[14] - qr[14])
            ) * 0.25
            self.e.copy_(self.e + self.alpha * (e_now - self.e))
            if bool(self.still[0] >= self.settle_n * 1.5):
                self.heavy.fill_(1.0 if bool(self.e[0] > self.thr) else 0.0)

        vx = float(x[0, 15])
        if vx >= self.v_up:
            self.cnt.add_(1.0)
        else:
            self.cnt.zero_()

        if bool(self.w[0] <= 0.01) or (vx >= self.v_dn):
            self.b_done.zero_()

        tgt = self.w[0]
        if vx < self.v_dn:
            if bool(self.w[0] > 0.5) and self.brake_hold_n > 0.0 and bool(self.b_done[0] < 0.5):
                wx = abs(float(x[0, 33]) / 0.25)
                wy = abs(float(x[0, 34]) / 0.25)
                gx = abs(float(x[0, 51]))
                gy = abs(float(x[0, 52]))
                quiet = (wx < self.hold_wx) and (wy < self.hold_wy) and (gx < self.hold_gx) and (gy < self.hold_gy)
                self.b_hold.add_(1.0)
                if quiet:
                    self.b_quiet.add_(1.0)
                else:
                    self.b_quiet.zero_()
                slow_ok = (self.vh_dn_max <= 0.0) or (abs(float(self.vh_ext[0])) < self.vh_dn_max)
                done_hold = (slow_ok and (
                    bool(self.b_hold[0] >= self.brake_hold_n) or (
                        bool(self.b_hold[0] >= self.brake_min_n) and bool(self.b_quiet[0] >= self.brake_quiet_n)
                    )
                )) or bool(self.b_hold[0] >= 200.0)
                if done_hold:
                    tgt = torch.zeros_like(self.w[0])
                    self.b_done.fill_(1.0)
                    self.b_hold.zero_()
                    self.b_quiet.zero_()
                else:
                    tgt = torch.ones_like(self.w[0])
            else:
                tgt = torch.zeros_like(self.w[0])
                self.b_hold.zero_()
                self.b_quiet.zero_()
        elif bool(self.cnt[0] >= self.n_up):
            tgt = torch.ones_like(self.w[0])
            self.b_hold.zero_()
            self.b_quiet.zero_()
            self.b_done.zero_()
        else:
            self.b_hold.zero_()
            self.b_quiet.zero_()
            self.b_done.zero_()

        self.w.copy_(torch.clamp(self.w + torch.clamp(tgt - self.w, -self.step_w, self.step_w), 0.0, 1.0))
        if bool(self.w[0] <= 0.01):
            self.b_done.zero_()
        wv_f = float(self.w[0])

        if wv_f <= 1e-4:
            xr = x.clone()
            xr[0, 246:342] = self.hist_r.reshape(-1)
            out = self.roll(xr).reshape(1, 16)
            self.hist_r.copy_(torch.cat((self.hist_r[1:], out), 0))
            self.hist_m.copy_(torch.cat((self.hist_m[1:], out), 0))
        elif wv_f >= 1.0 - 1e-4:
            xm = x.clone()
            xm[0, 246:342] = self.hist_m.reshape(-1)
            out = self.mid(xm).reshape(1, 16)
            self.hist_m.copy_(torch.cat((self.hist_m[1:], out), 0))
            self.hist_r.copy_(torch.cat((self.hist_r[1:], out), 0))
        else:
            xr = x.clone()
            xr[0, 246:342] = self.hist_r.reshape(-1)
            xm = x.clone()
            xm[0, 246:342] = self.hist_m.reshape(-1)
            a_r = self.roll(xr).reshape(1, 16)
            a_m = self.mid(xm).reshape(1, 16)
            out = (1.0 - self.w) * a_r + self.w * a_m
            self.hist_r.copy_(torch.cat((self.hist_r[1:], a_r), 0))
            self.hist_m.copy_(torch.cat((self.hist_m[1:], a_m), 0))

        if obs.dim() == 1:
            return out.reshape(16)
        return out


def _load(d):
    m = torch.jit.load(os.path.join(d, "final.pt"), map_location="cpu")
    return m if hasattr(m, "reset") else torch.jit.script(WithReset(m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roll")
    ap.add_argument("mid")
    ap.add_argument("out")
    ap.add_argument("--v_up", type=float, default=3.2)
    ap.add_argument("--v_dn", type=float, default=2.8)
    ap.add_argument("--n_up", type=int, default=3)
    ap.add_argument("--fade", type=int, default=10)
    ap.add_argument("--thr", type=float, default=0.210)
    ap.add_argument("--brake_hold_s", type=float, default=1.2)
    ap.add_argument("--brake_min_s", type=float, default=0.35)
    ap.add_argument("--brake_quiet_s", type=float, default=0.20)
    ap.add_argument("--vh_dn_max", type=float, default=3.0)
    a = ap.parse_args()
    m = torch.jit.script(
        GearSwitchLazy(
            _load(a.roll), _load(a.mid),
            v_up=a.v_up, v_dn=a.v_dn, n_up=a.n_up, fade=a.fade, thr=a.thr,
            brake_hold_s=a.brake_hold_s, brake_min_s=a.brake_min_s, brake_quiet_s=a.brake_quiet_s,
            vh_dn_max=a.vh_dn_max,
        )
    )
    os.makedirs(a.out, exist_ok=True)
    m.save(os.path.join(a.out, "final.pt"))
    shutil.copy(os.path.join(a.mid, "deploy.yaml"), os.path.join(a.out, "deploy.yaml"))
    m.reset()
    x = torch.zeros(1, 360)
    x[0, 246:342] = 0.01
    print("ok", tuple(m(x).shape), "vh_dn_max", a.vh_dn_max)


if __name__ == "__main__":
    main()
