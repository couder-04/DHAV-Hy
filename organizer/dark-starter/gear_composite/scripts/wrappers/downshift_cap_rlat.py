#!/usr/bin/env python3
"""DownshiftCapRlat: clean r_lat_ema-driven downshift protection with fast 1.0 s re-engagement on smooth ground."""
import argparse, os, shutil, torch
from torch import nn

DT = 0.02


class DownshiftCapRlat(nn.Module):
    def __init__(self, inner: nn.Module, v_cap: float = 5.5, v_trig: float = 5.8,
                 hold_s: float = 1.0, rate: float = 3.0):
        super().__init__()
        self.inner = inner
        self.v_cap: float = float(v_cap)
        self.v_trig: float = float(v_trig)
        self.hold_steps: float = float(hold_s) / DT
        self.dv: float = float(rate) * DT
        self.register_buffer("latch", torch.zeros(1))
        self.register_buffer("cap", torch.full((1,), 99.0))
        self.register_buffer("w_prev", torch.zeros(1))
        self.register_buffer("active", torch.zeros(1))

    @torch.jit.export
    def reset(self) -> None:
        self.inner.reset()
        self.latch.zero_()
        self.cap.fill_(99.0)
        self.w_prev.zero_()
        self.active.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.reshape(-1)
        if bool(x[326:342].abs().max() < 1e-6):
            self.latch.zero_()
            self.cap.fill_(99.0)
            self.w_prev.zero_()
            self.active.zero_()
        gear = self.inner.inner.inner.base.inner.inner.inner.inner.inner.inner.sub
        r = float(gear.r_peak[0])
        r_inst = float(gear.r_inst[0])
        w = float(gear.w[0])
        vh = float(self.inner.inner.vh[0])
        c = float(x[15])
        rough_now = (r > float(gear.r_on)) or (r_inst > float(gear.r_emerg))
        rough_drop = rough_now and float(self.w_prev[0]) > 0.5
        mid_fast_rough = w < 0.5 and rough_now and vh > self.v_trig and c >= float(gear.v_dn)
        if c > self.v_cap and vh > self.v_trig and (rough_drop or mid_fast_rough):
            if bool(self.active[0] < 0.5):
                self.cap.fill_(max(vh, self.v_cap))
            self.active.fill_(1.0)
            self.latch.fill_(self.hold_steps)
        if bool(self.active[0] > 0.5):
            if r < float(gear.r_off):
                self.latch.sub_(1.0)
            if float(self.latch[0]) > 0.0:
                self.cap.fill_(max(self.v_cap, float(self.cap[0]) - self.dv))
            else:
                self.cap.fill_(float(self.cap[0]) + self.dv)
                if float(self.cap[0]) >= c:
                    self.active.zero_()
                    self.cap.fill_(99.0)
        out_obs = obs
        if bool(self.active[0] > 0.5):
            y = x.clone()
            cap = float(self.cap[0])
            for i in range(6):
                y[3 * i] = torch.clamp(y[3 * i], max=cap)
            out_obs = y.reshape(obs.shape)
        a = self.inner(out_obs)
        self.w_prev.fill_(float(gear.w[0]))
        return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--v-cap", type=float, default=5.5)
    ap.add_argument("--v-trig", type=float, default=5.8)
    ap.add_argument("--hold-s", type=float, default=1.0)
    ap.add_argument("--rate", type=float, default=3.0)
    a = ap.parse_args()
    m = torch.jit.script(DownshiftCapRlat(
        torch.jit.load(os.path.join(a.inp, "final.pt"), map_location="cpu").eval(),
        a.v_cap, a.v_trig, a.hold_s, a.rate))
    os.makedirs(a.out, exist_ok=True)
    m.save(os.path.join(a.out, "final.pt"))
    shutil.copy(os.path.join(a.inp, "deploy.yaml"), os.path.join(a.out, "deploy.yaml"))
    m.reset()
    x = torch.zeros(1, 360); x[0, 246:342] = 0.01
    print("ok", tuple(m(x).shape))


if __name__ == "__main__":
    main()
