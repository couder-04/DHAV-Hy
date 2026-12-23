#!/usr/bin/env python3
"""Outer speed governor v2: Guard + immediate braking from capped speed (eliminates 1s dead-time on stick release).

Identical to rt10/guard/guard.py when accelerating or cruising, except when `raw < gs` (braking):
  instead of slewing down from the uncapped raw stick `gs=11.0` (which wastes ~1s doing nothing when
  `cap` was active), braking starts from `min(gs, g_prev)` and skips the 7.6 m/s sprint hold if `gs`
  was already below `hold_v`. Also supports optional mid-level brake hold (`mid_hold_v`).

    python guard2.py IN_DIR OUT_DIR [key=value ...]
"""
import os
import shutil
import sys

import torch
from torch import nn

DT = 0.02


class Guard2(nn.Module):
    def __init__(
        self,
        inner: nn.Module,
        v_hi: float = 11.0,
        v_lo: float = 4.5,
        r0: float = 1.05,
        r1: float = 1.5,
        tau_r: float = 1.0,
        lock_on: float = 99.0,
        lock_off: float = 0.7,
        lock_v: float = 5.5,
        lock_s: float = 30.0,
        dec: float = 8.0,
        hold_v: float = 7.6,
        hold_rate: float = 0.7,
        hold_max: float = 2.0,
        cap_dec: float = 6.0,
        gy_n: float = 0.21,
        wx_n: float = 4.4,
        wy_n: float = 2.6,
        gx_n: float = 0.20,
        mask_s: float = 2.5,
        mid_hold_v: float = 0.0,
        mid_hold_s: float = 0.0,
        cap_acc: float = 25.0,
        brake_v_frac: float = 0.65,
        brake_floor_min_vh: float = 1.5,
    ):
        super().__init__()
        self.inner = inner
        self.v_hi: float = float(v_hi)
        self.v_lo: float = float(v_lo)
        self.r0: float = float(r0)
        self.r1: float = float(r1)
        self.decay: float = float(torch.exp(torch.tensor(-DT / float(tau_r))))
        self.dec: float = float(dec) * DT
        self.cap_dec: float = float(cap_dec) * DT
        self.cap_acc: float = float(cap_acc) * DT
        self.hold_v: float = float(hold_v)
        self.hold_rate: float = float(hold_rate)
        self.hold_max: float = float(hold_max) / DT
        self.lock_on: float = float(lock_on)
        self.lock_off: float = float(lock_off)
        self.lock_v: float = float(lock_v)
        self.lock_n: float = float(lock_s) / DT
        self.gy_n: float = float(gy_n)
        self.wx_n: float = float(wx_n)
        self.wy_n: float = float(wy_n)
        self.gx_n: float = float(gx_n)
        self.mask_n: float = float(mask_s) / DT
        self.mid_hold_v: float = float(mid_hold_v)
        self.mid_hold_n: float = float(mid_hold_s) / DT
        self.brake_v_frac: float = float(brake_v_frac)
        self.brake_floor_min_vh: float = float(brake_floor_min_vh)
        self.register_buffer("hist", torch.zeros(6))
        # 0 gslew, 1 r, 2 mid_hold_cnt, 3 v_cap, 4 lock, 5 launch cnt, 6 hold cnt, 7 primed, 8 lock timer, 9 e, 10 idle cnt
        self.register_buffer("st", torch.zeros(11))
        self.register_buffer("vh_ext", torch.zeros(1))

    @torch.jit.export
    def reset(self):
        self.inner.reset()
        self.hist.zero_()
        self.st.zero_()
        self.vh_ext.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.reshape(1, 360).clone()
        if bool(x[0, 326:342].abs().max() < 1e-6):
            self.reset()
        raw = float(x[0, 15])
        if self.st[7] < 0.5:
            self.hist.fill_(raw)
            self.st[0] = raw
            self.st[3] = self.v_hi
            self.st[7] = 1.0

        gx = float(x[0, 51])
        gy = float(x[0, 52])
        wx = float(x[0, 33]) / 0.25
        wy = float(x[0, 34]) / 0.25

        if raw < 0.3:
            self.st[10] = self.st[10] + 1.0
            if bool(self.st[10] > 50.0):
                self.st[1] = 0.0
                self.st[4] = 0.0
                self.st[8] = 0.0
        else:
            self.st[10] = 0.0

        if raw < 1.0:
            self.st[5] = 0.0
        else:
            self.st[5] = self.st[5] + 1.0

        e = max(abs(gy) / self.gy_n, abs(wx) / self.wx_n, abs(wy) / self.wy_n)
        if bool(self.st[5] > self.mask_n):
            e = max(e, abs(gx) / self.gx_n)
        elif e < 1.6:
            e = 0.0

        gprev = float(self.hist[5])
        if raw < 7.5 or raw < float(self.st[0]) - 0.5:
            e = 0.0
        self.st[9] = e
        r = max(e, float(self.st[1]) * self.decay)
        self.st[1] = r

        if r > self.lock_on:
            self.st[4] = 1.0
            self.st[8] = 0.0
        elif bool(self.st[4] > 0.5):
            self.st[8] = self.st[8] + 1.0
            if r < self.lock_off and bool(self.st[8] > self.lock_n):
                self.st[4] = 0.0

        u = min(max((r - self.r0) / (self.r1 - self.r0), 0.0), 1.0)
        vc = self.v_hi + (self.v_lo - self.v_hi) * u
        if bool(self.st[4] > 0.5):
            vc = min(vc, self.lock_v)
        cap = float(self.st[3])
        cap = min(vc, cap + self.cap_acc) if vc >= cap else max(vc, cap - self.cap_dec)
        self.st[3] = cap

        gs = float(self.st[0])
        if raw >= gs:
            gs = raw
            self.st[6] = 0.0
            self.st[2] = 0.0
        else:
            # Start braking from the actually-applied command (eliminates dead-time when cap was active)
            if gs > gprev + 0.2:
                gs = gprev
            nxt = max(raw, gs - self.dec)
            vh_a = abs(float(self.vh_ext[0]))
            if self.brake_v_frac > 0.0 and vh_a > self.brake_floor_min_vh:
                v_floor = min(gs, self.brake_v_frac * vh_a)
                if nxt < v_floor:
                    nxt = v_floor
            if gs >= self.hold_v and nxt < self.hold_v and self.st[6] < self.hold_max and abs(wy) > self.hold_rate:
                nxt = self.hold_v
                self.st[6] = self.st[6] + 1.0
            elif gs >= self.hold_v and nxt < self.hold_v and self.st[6] < self.hold_max and gs <= self.hold_v + 1e-6:
                if abs(wy) > self.hold_rate:
                    nxt = self.hold_v
                    self.st[6] = self.st[6] + 1.0
            if self.mid_hold_v > 0.0 and gs >= self.mid_hold_v and nxt < self.mid_hold_v and self.st[2] < self.mid_hold_n:
                if abs(wy) > self.hold_rate or abs(wx) > 1.2 or abs(gx) > 0.12 or abs(gy) > 0.12:
                    nxt = self.mid_hold_v
                    self.st[2] = self.st[2] + 1.0
            gs = nxt
        self.st[0] = gs
        g = gs
        if raw >= 7.5:
            g = min(gs, cap)
        g = min(g, raw) if raw >= gs else g
        newh = torch.cat((self.hist[1:], torch.full((1,), g)), 0)
        self.hist.copy_(newh)
        x[0, 0:18:3] = self.hist
        out = self.inner(x)
        if obs.dim() == 1:
            return out.reshape(16)
        return out


def main():
    inp, out = sys.argv[1], sys.argv[2]
    kw = {}
    for s in sys.argv[3:]:
        k, v = s.split("=")
        kw[k] = float(v)
    inner = torch.jit.load(os.path.join(inp, "final.pt"), map_location="cpu")
    m = torch.jit.script(Guard2(inner, **kw))
    os.makedirs(out, exist_ok=True)
    m.save(os.path.join(out, "final.pt"))
    shutil.copy(os.path.join(inp, "deploy.yaml"), os.path.join(out, "deploy.yaml"))
    m.reset()
    x = torch.zeros(360)
    x[246:342] = 0.01
    print("ok", tuple(m(x).shape))


if __name__ == "__main__":
    main()
