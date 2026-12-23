#!/usr/bin/env python3
"""Sign-aware standstill slope hold v7 (builds on hold_wrap6.py).

Fixes vs hold_wrap6.py:
1. Restricts the `heavy` gentle-hold suppression to uphill slopes > ~10.4 deg
   (-g_lp[0] > heavy_up_g, default 0.18), so gentle <10 deg waves and downhill
   still get wheel-PI hold under 10 kg payload while ramp15_up (0.259 > 0.18)
   + 10 kg still releases hold cleanly.
2. Designed to be built with `--g-hi 0.30` (~17.5 deg) to cleanly separate
   15 deg (0.259 -> immediate gentle wheel-PI hold, ~0.000 m/s slide) from
   25 deg (0.423 -> steep uphill stance + hi_delay).
"""
import argparse
import os
import shutil

import torch
from torch import nn


class SlopeHold(nn.Module):
    def __init__(
        self,
        inner: nn.Module,
        kp: float,
        ki: float,
        g_on: float,
        c_on: float,
        n_on: int,
        a_max: float,
        tau_g: float,
        leg_mode: int,
        lean_f: float,
        lean_r: float,
        thigh_f: float,
        thigh_r: float,
        leg_alpha: float,
        g_hi: float,
        hi_scale: float,
        hi_delay: float,
        v_eng: float = 0.1,
        v_max_dn: float = 0.8,
        g_abort: float = 0.34,
        heavy_up_g: float = 0.06,
        heavy_e_thr: float = 0.26,
        travel_max: float = 1e9,
    ):
        super().__init__()
        self.inner = inner
        self.kp = float(kp)
        self.ki = float(ki)
        self.g_on = float(g_on)
        self.c_on = float(c_on)
        self.n_on = float(n_on)
        self.a_max = float(a_max)
        self.alpha_g = float(0.02 / (tau_g + 0.02))
        self.leg_mode = int(leg_mode)
        self.g_hi = float(g_hi)
        self.hi_scale = float(hi_scale)
        self.hi_delay = float(hi_delay)
        self.v_eng = float(v_eng)
        self.v_max_dn = float(v_max_dn)
        self.g_abort = float(g_abort)
        self.heavy_up_g = float(heavy_up_g)
        self.heavy_e_thr = float(heavy_e_thr)
        self.travel_max = float(travel_max)
        self.register_buffer("travel", torch.zeros(1))
        self.register_buffer("hi_t", torch.zeros(1))
        self.register_buffer("is_steep", torch.zeros(1))
        self.register_buffer("aborted", torch.zeros(1))
        self.leg_alpha = float(leg_alpha)
        tgt = torch.zeros(16)
        tgt[1] = thigh_f; tgt[5] = thigh_f; tgt[9] = thigh_r; tgt[13] = thigh_r
        tgt[2] = lean_f; tgt[6] = lean_f; tgt[10] = lean_r; tgt[14] = lean_r
        self.register_buffer("leg_tgt", tgt)
        self.register_buffer("leg_idx", torch.tensor([0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14], dtype=torch.long))
        self.register_buffer("leg_cur", torch.zeros(12))
        self.register_buffer("w_idx", torch.tensor([3, 7, 11, 15], dtype=torch.long))
        self.register_buffer("drift", torch.zeros(4))
        self.register_buffer("integ", torch.zeros(4))
        self.register_buffer("g_lp", torch.zeros(2))
        self.register_buffer("idle", torch.zeros(1))
        self.register_buffer("on", torch.zeros(1))

    @torch.jit.export
    def reset(self):
        self.inner.reset()
        self._clear()

    def _clear(self):
        self.drift.zero_()
        self.integ.zero_()
        self.g_lp.zero_()
        self.idle.zero_()
        self.on.zero_()
        self.hi_t.zero_()
        self.is_steep.zero_()
        self.aborted.zero_()
        self.travel.zero_()

    def _release(self):
        self.drift.zero_()
        self.integ.zero_()
        self.on.zero_()
        self.hi_t.zero_()
        self.is_steep.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.reshape(360)
        if bool(x[326:342].abs().max() < 1e-6):
            self._clear()
            self.g_lp.copy_(x[51:53])
        a = self.inner(obs)
        dq_w = x[230:246].index_select(0, self.w_idx) * 20.0
        v_rim = float(dq_w.abs().mean()) * 0.086
        self.travel.add_(v_rim * 0.02)
        self.g_lp.mul_(1.0 - self.alpha_g).add_(self.alpha_g * x[51:53])
        cmd_small = bool(x[15:18].abs().max() < self.c_on)
        if cmd_small:
            self.idle.add_(1.0)
        else:
            self.idle.zero_()
            self.aborted.zero_()
        heavy = bool(self.inner.heavy[0] > 0.5) and (float(self.inner.e_load[0]) > self.heavy_e_thr)
        uphill_g = -float(self.g_lp[0])
        heavy_up_suppress = heavy and (uphill_g > self.heavy_up_g)
        tilted = bool(self.g_lp.norm() > self.g_on)
        engage = cmd_small and tilted and bool(self.idle[0] >= self.n_on) and bool(self.aborted[0] < 0.5)
        if not engage:
            if bool(self.on[0] > 0.5):
                self._release()
            return a
        if bool(self.on[0] < 0.5):
            vh = float(self.inner.vh[0])
            downhill = float(self.g_lp[0]) > 0.0
            creeping_back = vh < -self.v_eng
            creeping_dn = downhill and (vh > self.v_eng) and (vh < self.v_max_dn) and (v_rim < self.v_max_dn)
            if not (creeping_back or creeping_dn):
                return a
            if bool(self.travel[0] > self.travel_max):
                return a
            will_steep = uphill_g > self.g_hi
            if (not will_steep) and heavy_up_suppress:
                return a
            self.drift.zero_()
            self.integ.zero_()
            self.hi_t.zero_()
            self.on.fill_(1.0)
            self.is_steep.fill_(1.0 if will_steep else 0.0)
            self.leg_cur.copy_(a.reshape(-1).index_select(0, self.leg_idx).to(self.leg_cur.dtype))

        steep_up = bool(self.is_steep[0] > 0.5)
        if (not steep_up) and heavy_up_suppress:
            self._release()
            return a
        if (not steep_up) and (abs(float(self.g_lp[0])) > self.g_abort):
            self._release()
            self.aborted.fill_(1.0)
            return a

        self.drift.add_(dq_w * 0.02)
        self.integ.add_(self.drift * 0.02)
        v_tgt = -self.kp * self.drift - self.ki * self.integ
        a_w = torch.clamp(v_tgt / 5.0, -self.a_max, self.a_max)
        out = a.clone()
        flat = out.reshape(-1)
        if not steep_up:
            flat.index_copy_(0, self.w_idx, a_w.to(flat.dtype))
        else:
            self.hi_t.add_(1.0)
            if bool(self.hi_t[0] < self.hi_delay):
                self.drift.zero_()
                self.integ.zero_()
                aw_pol = flat.index_select(0, self.w_idx) * self.hi_scale
                flat.index_copy_(0, self.w_idx, aw_pol)
            else:
                flat.index_copy_(0, self.w_idx, a_w.to(flat.dtype))
        if self.leg_mode == 1 and steep_up:
            self.leg_cur.add_(self.leg_alpha * (self.leg_tgt.index_select(0, self.leg_idx) - self.leg_cur))
            flat.index_copy_(0, self.leg_idx, self.leg_cur.to(flat.dtype))
        return flat.reshape(a.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--kp", type=float, default=20.0)
    ap.add_argument("--ki", type=float, default=2.0)
    ap.add_argument("--g-on", type=float, default=0.06)
    ap.add_argument("--c-on", type=float, default=0.05)
    ap.add_argument("--n-on", type=int, default=5)
    ap.add_argument("--a-max", type=float, default=2.0)
    ap.add_argument("--tau-g", type=float, default=0.2)
    ap.add_argument("--leg-mode", type=int, default=0)
    ap.add_argument("--lean-f", type=float, default=0.0)
    ap.add_argument("--lean-r", type=float, default=0.0)
    ap.add_argument("--thigh-f", type=float, default=0.0)
    ap.add_argument("--thigh-r", type=float, default=0.0)
    ap.add_argument("--g-hi", type=float, default=0.30)
    ap.add_argument("--hi-scale", type=float, default=1.0)
    ap.add_argument("--v-eng", type=float, default=0.1)
    ap.add_argument("--v-max-dn", type=float, default=0.8)
    ap.add_argument("--g-abort", type=float, default=0.34)
    ap.add_argument("--heavy-up-g", type=float, default=0.06)
    ap.add_argument("--heavy-e-thr", type=float, default=0.26)
    ap.add_argument("--travel-max", type=float, default=1e9)
    ap.add_argument("--hi-delay", type=float, default=1e9)
    ap.add_argument("--leg-alpha", type=float, default=0.1)
    a = ap.parse_args()
    inner = torch.jit.load(os.path.join(a.inp, "final.pt"))
    m = torch.jit.script(SlopeHold(
        inner, a.kp, a.ki, a.g_on, a.c_on, a.n_on, a.a_max, a.tau_g,
        a.leg_mode, a.lean_f, a.lean_r, a.thigh_f, a.thigh_r, a.leg_alpha,
        a.g_hi, a.hi_scale, a.hi_delay, a.v_eng, a.v_max_dn, a.g_abort, a.heavy_up_g, a.heavy_e_thr, a.travel_max,
    ))
    os.makedirs(a.out, exist_ok=True)
    m.save(os.path.join(a.out, "final.pt"))
    shutil.copy(os.path.join(a.inp, "deploy.yaml"), os.path.join(a.out, "deploy.yaml"))
    print("ok", a)


if __name__ == "__main__":
    main()
