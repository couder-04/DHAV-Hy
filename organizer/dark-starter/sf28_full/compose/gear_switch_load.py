#!/usr/bin/env python3
"""Roll-to-mid gear switcher with standstill payload-aware mid-net selection and safe brake downshift hold.

Fixes two bugs in the older stacked GearSwitch(roll, LoadSwitch(light, heavy)):
1. LoadSwitch used to sit inside GearSwitch, where `obs[326:342]` had been overwritten by the inactive
   mid net's own action history (`hist_high`), shifting calf error `e` up by ~0.07 rad and causing 8/9
   empty seeds to false-trigger `heavy=1`. Here we read the TRUE applied last action `obs[326:342]`
   BEFORE substituting per-net action histories, and default `thr=0.210` (empty max 0.177, 10 kg min 0.243).
2. During hard braking, `vx_cmd` drops below `v_dn` while the robot is still moving 4-5 m/s and pitching/
   rolling heavily, causing the roll net (trained <= 3.3 m/s) to nose over. When `brake_hold_s > 0`,
   downshifting from mid (`w > 0.5`) to roll waits until body rates/tilt settle (`|wx| < hold_wx`,
   `|wy| < hold_wy`, `|gx| < hold_gx`, `|gy| < hold_gy` for `settle_brake_s`) or `brake_hold_s` elapses.

    python gear_switch_load.py ROLL_DIR MID_LIGHT_DIR MID_HEAVY_DIR OUT_DIR [options]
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


class GearSwitchLoad(nn.Module):
    def __init__(
        self,
        roll: nn.Module,
        mid_light: nn.Module,
        mid_heavy: nn.Module,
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
    ):
        super().__init__()
        self.roll = roll
        self.mid_light = mid_light
        self.mid_heavy = mid_heavy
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

        self.register_buffer("hist_r", torch.zeros(6, 16))
        self.register_buffer("hist_l", torch.zeros(6, 16))
        self.register_buffer("hist_h", torch.zeros(6, 16))
        self.register_buffer("primed", torch.zeros(1))
        self.register_buffer("cnt", torch.zeros(1))
        self.register_buffer("w", torch.zeros(1))          # 0 = roll, 1 = mid
        self.register_buffer("still", torch.zeros(1))
        self.register_buffer("e", torch.zeros(1))
        self.register_buffer("heavy", torch.zeros(1))
        self.register_buffer("b_hold", torch.zeros(1))     # steps spent holding mid on downshift
        self.register_buffer("b_quiet", torch.zeros(1))    # consecutive quiet steps while holding

    @torch.jit.export
    def reset(self):
        self.roll.reset()
        self.mid_light.reset()
        self.mid_heavy.reset()
        self.hist_r.zero_()
        self.hist_l.zero_()
        self.hist_h.zero_()
        self.primed.zero_()
        self.cnt.zero_()
        self.w.zero_()
        self.still.zero_()
        self.e.zero_()
        self.heavy.zero_()
        self.b_hold.zero_()
        self.b_quiet.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.reshape(1, 360)
        if bool(x[0, 326:342].abs().max() < 1e-6):
            self.reset()
        if self.primed[0] < 0.5:
            la = x[0, 246:342].reshape(6, 16)
            self.hist_r.copy_(la)
            self.hist_l.copy_(la)
            self.hist_h.copy_(la)
            self.primed.fill_(1.0)

        # True standstill payload detection using the REAL applied last action (before history substitution)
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

        xr = x.clone()
        xr[0, 246:342] = self.hist_r.reshape(-1)
        xl = x.clone()
        xl[0, 246:342] = self.hist_l.reshape(-1)
        xh = x.clone()
        xh[0, 246:342] = self.hist_h.reshape(-1)

        a_r = self.roll(xr).reshape(1, 16)
        a_l = self.mid_light(xl).reshape(1, 16)
        a_h = self.mid_heavy(xh).reshape(1, 16)
        a_mid = a_h if bool(self.heavy[0] > 0.5) else a_l

        vx = float(x[0, 15])
        if vx >= self.v_up:
            self.cnt.add_(1.0)
        else:
            self.cnt.zero_()

        tgt = self.w[0]
        if vx < self.v_dn:
            if bool(self.w[0] > 0.5) and self.brake_hold_n > 0.0:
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
                done_hold = bool(self.b_hold[0] >= self.brake_hold_n) or (
                    bool(self.b_hold[0] >= self.brake_min_n) and bool(self.b_quiet[0] >= self.brake_quiet_n)
                )
                if done_hold:
                    tgt = torch.zeros_like(self.w[0])
                else:
                    tgt = torch.ones_like(self.w[0])
            else:
                tgt = torch.zeros_like(self.w[0])
        elif bool(self.cnt[0] >= self.n_up):
            tgt = torch.ones_like(self.w[0])
            self.b_hold.zero_()
            self.b_quiet.zero_()
        else:
            self.b_hold.zero_()
            self.b_quiet.zero_()

        self.w.copy_(torch.clamp(self.w + torch.clamp(tgt - self.w, -self.step_w, self.step_w), 0.0, 1.0))
        if bool(self.w[0] < 0.01):
            self.b_hold.zero_()
            self.b_quiet.zero_()

        out = (1.0 - self.w) * a_r + self.w * a_mid
        self.hist_r.copy_(torch.cat((self.hist_r[1:], a_r), 0))
        self.hist_l.copy_(torch.cat((self.hist_l[1:], a_l), 0))
        self.hist_h.copy_(torch.cat((self.hist_h[1:], a_h), 0))
        if obs.dim() == 1:
            return out.reshape(16)
        return out


def load_with_reset(path: str) -> nn.Module:
    m = torch.jit.load(path, map_location="cpu")
    return m if hasattr(m, "reset") else torch.jit.script(WithReset(m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roll")
    ap.add_argument("mid_light")
    ap.add_argument("mid_heavy")
    ap.add_argument("out")
    ap.add_argument("--v_up", type=float, default=3.2)
    ap.add_argument("--v_dn", type=float, default=2.8)
    ap.add_argument("--n_up", type=int, default=3)
    ap.add_argument("--fade", type=int, default=10)
    ap.add_argument("--thr", type=float, default=0.210)
    ap.add_argument("--settle_s", type=float, default=1.0)
    ap.add_argument("--tau_s", type=float, default=0.4)
    ap.add_argument("--brake_hold_s", type=float, default=1.2)
    ap.add_argument("--brake_min_s", type=float, default=0.35)
    ap.add_argument("--brake_quiet_s", type=float, default=0.20)
    ap.add_argument("--hold_wx", type=float, default=1.2)
    ap.add_argument("--hold_wy", type=float, default=1.2)
    ap.add_argument("--hold_gx", type=float, default=0.14)
    ap.add_argument("--hold_gy", type=float, default=0.14)
    a = ap.parse_args()
    roll = load_with_reset(os.path.join(a.roll, "final.pt"))
    mid_l = load_with_reset(os.path.join(a.mid_light, "final.pt"))
    mid_h = load_with_reset(os.path.join(a.mid_heavy, "final.pt"))
    m = torch.jit.script(
        GearSwitchLoad(
            roll, mid_l, mid_h,
            a.v_up, a.v_dn, a.n_up, a.fade,
            a.thr, a.settle_s, a.tau_s,
            a.brake_hold_s, a.brake_min_s, a.brake_quiet_s,
            a.hold_wx, a.hold_wy, a.hold_gx, a.hold_gy,
        )
    )
    os.makedirs(a.out, exist_ok=True)
    m.save(os.path.join(a.out, "final.pt"))
    shutil.copy(os.path.join(a.roll, "deploy.yaml"), os.path.join(a.out, "deploy.yaml"))
    m.reset()
    x = torch.zeros(360)
    x[246:342] = 0.01
    print("ok", tuple(m(x).shape))


if __name__ == "__main__":
    main()
