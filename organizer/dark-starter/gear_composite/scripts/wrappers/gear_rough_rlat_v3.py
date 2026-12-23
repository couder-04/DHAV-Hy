#!/usr/bin/env python3
"""GearRoughRlatV2: OOD-invariant high-pass lateral disturbance (r_lat_ema) + vh_ext gate + low.w gate."""
import argparse
import os
import shutil

import torch
from torch import nn


class WithReset(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    @torch.jit.export
    def reset(self) -> None:
        return

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_with_reset(path: str):
    m = torch.jit.load(path, map_location="cpu").eval()
    if hasattr(m, "reset"):
        return m
    return torch.jit.script(WithReset(m))


class GearRoughRlatV2(nn.Module):
    def __init__(
        self,
        low: nn.Module,
        high: nn.Module,
        v_up: float = 8.0,
        v_dn: float = 7.0,
        n_up: int = 3,
        fade: int = 10,
        r_on: float = 0.75,
        r_off: float = 0.55,
        r_emerg: float = 1.35,
        r_on_hi: float = 0.60,
        r_emerg_hi: float = 1.10,
        hi_v_thr: float = 6.5,
        t_smooth: float = 0.4,
        t_smooth_rough: float = 2.5,
        r_off_rough: float = 0.45,
        vh_up_rough: float = 3.8,
        dwell_s: float = 0.5,
        vh_up_min: float = 2.0,
        gy_n: float = 0.18,
        wx_n: float = 4.0,
        dt: float = 0.02,
        tau_gy: float = 0.50,
        tau_r: float = 0.25,
        gyro_scale: float = 0.25,
    ):
        super().__init__()
        self.low = low
        self.high = high
        self.v_up: float = float(v_up)
        self.v_dn: float = float(v_dn)
        self.n_up: float = float(n_up)
        self.step_w: float = 1.0 / max(1, int(fade))
        self.r_on: float = float(r_on)
        self.r_off: float = float(r_off)
        self.r_emerg: float = float(r_emerg)
        self.r_on_hi: float = float(r_on_hi)
        self.r_emerg_hi: float = float(r_emerg_hi)
        self.hi_v_thr: float = float(hi_v_thr)
        self.n_smooth: float = max(1.0, float(t_smooth) / dt)
        self.n_smooth_rough: float = max(1.0, float(t_smooth_rough) / dt)
        self.r_off_rough: float = float(r_off_rough)
        self.vh_up_rough: float = float(vh_up_rough)
        self.dwell_n: float = max(0.0, float(dwell_s) / dt)
        self.vh_up_min: float = float(vh_up_min)
        self.gy_n: float = float(gy_n)
        self.wx_n: float = float(wx_n)
        self.alpha_gy: float = dt / (float(tau_gy) + dt)
        self.alpha_r: float = dt / (float(tau_r) + dt)
        self.gyro_scale: float = float(gyro_scale)

        self.register_buffer("hist_low", torch.zeros(6, 16))
        self.register_buffer("hist_high", torch.zeros(6, 16))
        self.register_buffer("cnt", torch.zeros(1))
        self.register_buffer("w", torch.zeros(1))
        self.register_buffer("primed", torch.zeros(1))
        self.register_buffer("gy_ema", torch.zeros(1))
        self.register_buffer("r_peak", torch.zeros(1))  # holds r_lat_ema for DownshiftCapRlat
        self.register_buffer("r_inst", torch.zeros(1))
        self.register_buffer("smooth_cnt", torch.zeros(1))
        self.register_buffer("dwell_cnt", torch.zeros(1))
        self.register_buffer("gear_tgt", torch.zeros(1))
        self.register_buffer("vh_ext", torch.zeros(1))
        self.register_buffer("rough_latched", torch.zeros(1))
        self.register_buffer("stop_cnt", torch.zeros(1))

    @torch.jit.export
    def reset(self) -> None:
        self.low.reset()
        self.high.reset()
        self.hist_low.zero_()
        self.hist_high.zero_()
        self.cnt.zero_()
        self.w.zero_()
        self.primed.zero_()
        self.gy_ema.zero_()
        self.r_peak.zero_()
        self.r_inst.zero_()
        self.smooth_cnt.zero_()
        self.dwell_cnt.zero_()
        self.gear_tgt.zero_()
        self.vh_ext.zero_()
        self.rough_latched.zero_()
        self.stop_cnt.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.reshape(1, 360)
        if bool(x[0, 326:342].abs().max() < 1e-6):
            self.reset()
        gy = float(x[0, 52])
        wx = float(x[0, 33]) / self.gyro_scale
        if self.primed[0] < 0.5:
            la = x[0, 246:342].reshape(6, 16)
            self.hist_low.copy_(la)
            self.hist_high.copy_(la)
            self.gy_ema.fill_(gy)
            self.primed.fill_(1.0)
        else:
            self.gy_ema.copy_(self.gy_ema + self.alpha_gy * (gy - self.gy_ema))

        dgy = gy - float(self.gy_ema[0])
        r_inst = max(abs(dgy) / self.gy_n, abs(wx) / self.wx_n)
        r_ema = float(self.r_peak[0]) + self.alpha_r * (r_inst - float(self.r_peak[0]))
        self.r_peak.fill_(r_ema)
        self.r_inst.fill_(r_inst)

        vx = float(x[0, 15])
        vh_a = abs(float(self.vh_ext[0]))
        if vx < 0.5 and vh_a < 0.5:
            self.stop_cnt.add_(1.0)
            if bool(self.stop_cnt[0] >= 50.0):
                self.rough_latched.zero_()
        else:
            self.stop_cnt.zero_()

        if vx >= self.v_up:
            self.cnt.add_(1.0)
        else:
            self.cnt.zero_()

        latched = bool(self.rough_latched[0] > 0.5)
        r_off_eff = self.r_off_rough if latched else self.r_off
        if r_ema < r_off_eff:
            self.smooth_cnt.add_(1.0)
        else:
            self.smooth_cnt.zero_()

        if float(self.dwell_cnt[0]) > 0.0:
            self.dwell_cnt.sub_(1.0)

        hi_spd = vh_a > self.hi_v_thr
        r_on_eff = self.r_on_hi if hi_spd else self.r_on
        r_em_eff = self.r_emerg_hi if hi_spd else self.r_emerg

        emerg = (r_inst > r_em_eff) or (vx < 1.0)
        rough_trip = (r_ema > r_on_eff) or (r_inst > r_em_eff)
        dwell_ok = (float(self.dwell_cnt[0]) <= 0.0) or emerg
        vh_req = self.vh_up_rough if latched else self.vh_up_min
        n_sm_req = self.n_smooth_rough if latched else self.n_smooth
        vh_ok = (vh_req <= 0.0) or (vh_a >= vh_req)
        mid_ready = float(self.low.w[0]) >= 0.99

        if float(self.gear_tgt[0]) > 0.5:
            if (vx < self.v_dn and dwell_ok) or rough_trip:
                self.gear_tgt.zero_()
                self.dwell_cnt.fill_(self.dwell_n)
                if rough_trip:
                    self.rough_latched.fill_(1.0)
                    self.smooth_cnt.zero_()
        else:
            if rough_trip:
                self.rough_latched.fill_(1.0)
                self.smooth_cnt.zero_()
            if dwell_ok and mid_ready and vh_ok and bool(self.cnt[0] >= self.n_up) and bool(self.smooth_cnt[0] >= n_sm_req):
                self.gear_tgt.fill_(1.0)
                self.dwell_cnt.fill_(self.dwell_n)
                self.rough_latched.zero_()

        tgt = self.gear_tgt[0]
        self.w.copy_(torch.clamp(self.w + torch.clamp(tgt - self.w, -self.step_w, self.step_w), 0.0, 1.0))
        wv_f = float(self.w[0])

        if wv_f <= 1e-4:
            xl = x.clone()
            xl[0, 246:342] = self.hist_low.reshape(-1)
            out = self.low(xl).reshape(1, 16)
            self.hist_low.copy_(torch.cat((self.hist_low[1:], out), 0))
            self.hist_high.copy_(torch.cat((self.hist_high[1:], out), 0))
        elif wv_f >= 1.0 - 1e-4:
            xh = x.clone()
            xh[0, 246:342] = self.hist_high.reshape(-1)
            out = self.high(xh).reshape(1, 16)
            self.hist_high.copy_(torch.cat((self.hist_high[1:], out), 0))
            self.hist_low.copy_(torch.cat((self.hist_low[1:], out), 0))
        else:
            xl = x.clone()
            xl[0, 246:342] = self.hist_low.reshape(-1)
            xh = x.clone()
            xh[0, 246:342] = self.hist_high.reshape(-1)
            a_low = self.low(xl).reshape(1, 16)
            a_high = self.high(xh).reshape(1, 16)
            out = (1.0 - self.w) * a_low + self.w * a_high
            self.hist_low.copy_(torch.cat((self.hist_low[1:], a_low), 0))
            self.hist_high.copy_(torch.cat((self.hist_high[1:], a_high), 0))

        if obs.dim() == 1:
            return out.reshape(16)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("low")
    ap.add_argument("high")
    ap.add_argument("out")
    ap.add_argument("--v_up", type=float, default=8.0)
    ap.add_argument("--v_dn", type=float, default=7.0)
    ap.add_argument("--n_up", type=int, default=3)
    ap.add_argument("--fade", type=int, default=10)
    ap.add_argument("--r_on", type=float, default=0.75)
    ap.add_argument("--r_off", type=float, default=0.55)
    ap.add_argument("--r_emerg", type=float, default=1.35)
    ap.add_argument("--r_on_hi", type=float, default=0.60)
    ap.add_argument("--r_emerg_hi", type=float, default=1.10)
    ap.add_argument("--hi_v_thr", type=float, default=6.5)
    ap.add_argument("--t_smooth", type=float, default=0.4)
    ap.add_argument("--t_smooth_rough", type=float, default=2.5)
    ap.add_argument("--r_off_rough", type=float, default=0.45)
    ap.add_argument("--vh_up_rough", type=float, default=3.8)
    ap.add_argument("--dwell_s", type=float, default=0.5)
    ap.add_argument("--vh_up_min", type=float, default=2.0)
    a = ap.parse_args()
    m = torch.jit.script(
        GearRoughRlatV2(
            load_with_reset(os.path.join(a.low, "final.pt")),
            load_with_reset(os.path.join(a.high, "final.pt")),
            a.v_up,
            a.v_dn,
            a.n_up,
            a.fade,
            a.r_on,
            a.r_off,
            a.r_emerg,
            a.r_on_hi,
            a.r_emerg_hi,
            a.hi_v_thr,
            a.t_smooth,
            a.t_smooth_rough,
            a.r_off_rough,
            a.vh_up_rough,
            a.dwell_s,
            a.vh_up_min,
        )
    )
    os.makedirs(a.out, exist_ok=True)
    m.save(os.path.join(a.out, "final.pt"))
    shutil.copy(os.path.join(a.high, "deploy.yaml"), os.path.join(a.out, "deploy.yaml"))
    m.reset()
    x = torch.zeros(1, 360)
    x[0, 53] = -1.0
    x[0, 246:342] = 0.01
    print("ok", tuple(m(x).shape))


if __name__ == "__main__":
    main()
