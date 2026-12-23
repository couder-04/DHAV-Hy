#!/usr/bin/env python3
"""Push recovery by stepping v2 (outermost wrapper): handles side pushes both from standstill AND while rolling.

- Standstill (|vx_cmd| < 0.3): identical to push_step.py (|wx| > thr_still = 0.6 rad/s triggers within ~80 ms).
- Rolling (0.3 <= |vx_cmd| <= vx_max = 2.6): detects sustained roll build-up using high-pass-filtered projected
  gravity dgy = gy - gy_ema (removes static IMU tilt bias): triggers when |wx| > thr_roll (0.45 rad/s),
  |dgy| > gy_thr (0.080, ~4.6 deg), and -wx * dgy > prod_thr (0.045, roll rate and roll angle building in the
  same direction). On 5 cm rough bumps while rolling at 2 m/s, |dgy| <= 0.066 and -wx*dgy <= 0.035 (no false
  triggers); on a 250 N side push at 2 m/s, |dgy| reaches 0.086-0.15 and -wx*dgy reaches 0.065+.

    python push_step2.py IN_DIR OUT_DIR [options]
"""
import argparse
import os
import shutil

import torch
from torch import nn

DT = 0.02


class PushStep2(nn.Module):
    def __init__(
        self,
        inner: nn.Module,
        thr: float = 0.6,
        v_push: float = 0.5,
        hold_s: float = 1.0,
        refr_s: float = 0.6,
        vx_still: float = 0.3,
        vx_max: float = 2.6,
        thr_roll: float = 0.45,
        gy_thr: float = 0.080,
        prod_thr: float = 0.045,
        gy_tau: float = 2.0,
        still_vh_max: float = 0.8,
    ):
        super().__init__()
        self.inner = inner
        self.thr: float = float(thr)
        self.v_push: float = float(v_push)
        self.hold_n: float = float(hold_s) / DT
        self.refr_n: float = float(refr_s) / DT
        self.vx_still: float = float(vx_still)
        self.vx_max: float = float(vx_max)
        self.thr_roll: float = float(thr_roll)
        self.gy_thr: float = float(gy_thr)
        self.prod_thr: float = float(prod_thr)
        self.alpha_gy: float = DT / (float(gy_tau) + DT)
        self.still_vh_max: float = float(still_vh_max)
        self.register_buffer("t_on", torch.zeros(1))
        self.register_buffer("t_ref", torch.zeros(1))
        self.register_buffer("t_cool", torch.zeros(1))
        self.register_buffer("dirn", torch.zeros(1))
        self.register_buffer("gy_ema", torch.zeros(1))
        self.register_buffer("primed", torch.zeros(1))
        self.register_buffer("vh_ext", torch.zeros(1))

    @torch.jit.export
    def reset(self):
        self.inner.reset()
        self.t_on.zero_()
        self.t_ref.zero_()
        self.t_cool.zero_()
        self.dirn.zero_()
        self.gy_ema.zero_()
        self.primed.zero_()
        self.vh_ext.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.reshape(1, 360).clone()
        if bool(x[0, 326:342].abs().max() < 1e-6):
            self.reset()
        gy = float(x[0, 52])
        if self.primed[0] < 0.5:
            self.gy_ema.fill_(gy)
            self.primed.fill_(1.0)
        else:
            self.gy_ema.copy_(self.gy_ema + self.alpha_gy * (gy - self.gy_ema))
        dgy = gy - float(self.gy_ema[0])

        wx = float(x[0, 33]) / 0.25
        vx = abs(float(x[0, 15]))
        # Never arm push-stepping during high-speed braking (cmd dropped from > vx_max to 0 while robot still moving fast)
        if vx > self.vx_max:
            self.t_cool.fill_(175.0)  # 3.5 s cooldown after fast driving
        elif float(self.t_cool[0]) > 0.0:
            self.t_cool.sub_(1.0)
        cool_ok = float(self.t_cool[0]) <= 0.0
        no_lat_turn = abs(float(x[0, 16])) < 0.1 and abs(float(x[0, 17])) < 0.15 and cool_ok
        still_armed = (vx < self.vx_still) and (abs(float(self.vh_ext[0])) < self.still_vh_max) and no_lat_turn
        roll_armed = (vx >= self.vx_still) and (vx <= self.vx_max) and no_lat_turn
        armed = still_armed or roll_armed

        if float(self.t_on[0]) > 0.0:
            self.t_on.sub_(1.0)
            if float(self.t_on[0]) <= 0.0:
                self.t_ref.fill_(self.refr_n)
        elif float(self.t_ref[0]) > 0.0:
            self.t_ref.sub_(1.0)
        elif still_armed and abs(wx) > self.thr:
            self.dirn.fill_(-1.0 if wx > 0.0 else 1.0)
            self.t_on.fill_(self.hold_n)
        elif roll_armed and abs(wx) > self.thr_roll and abs(dgy) > self.gy_thr and (-wx * dgy) > self.prod_thr:
            self.dirn.fill_(-1.0 if wx > 0.0 else 1.0)
            self.t_on.fill_(self.hold_n)

        if float(self.t_on[0]) > 0.0 and armed:
            frac = min(1.0, float(self.t_on[0]) / (0.3 * self.hold_n))
            x[0, 1:18:3] = torch.zeros_like(x[0, 1:18:3]) + float(self.dirn[0]) * self.v_push * frac
        return self.inner(x.reshape(obs.shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--thr", type=float, default=0.6)
    ap.add_argument("--v_push", type=float, default=0.5)
    ap.add_argument("--hold_s", type=float, default=1.0)
    ap.add_argument("--refr_s", type=float, default=0.6)
    ap.add_argument("--vx_still", type=float, default=0.3)
    ap.add_argument("--vx_max", type=float, default=2.6)
    ap.add_argument("--thr_roll", type=float, default=0.45)
    ap.add_argument("--gy_thr", type=float, default=0.080)
    ap.add_argument("--prod_thr", type=float, default=0.045)
    a = ap.parse_args()
    inner = torch.jit.load(os.path.join(a.inp, "final.pt"), map_location="cpu")
    m = torch.jit.script(
        PushStep2(
            inner, a.thr, a.v_push, a.hold_s, a.refr_s,
            a.vx_still, a.vx_max, a.thr_roll, a.gy_thr, a.prod_thr,
        )
    )
    os.makedirs(a.out, exist_ok=True)
    m.save(os.path.join(a.out, "final.pt"))
    shutil.copy(os.path.join(a.inp, "deploy.yaml"), os.path.join(a.out, "deploy.yaml"))
    m.reset()
    x = torch.zeros(360)
    x[246:342] = 0.01
    x[53] = -1.0
    print("ok", tuple(m(x).shape))


if __name__ == "__main__":
    main()
