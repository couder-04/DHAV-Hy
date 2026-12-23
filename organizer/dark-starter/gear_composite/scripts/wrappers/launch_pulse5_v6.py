#!/usr/bin/env python3
"""Launch pulse v5_v4 (builds on launch_pulse5_v3.py).

Changes vs v3:
1. Populates BOTH ComboLazy.vh_ext AND GearSwitchLazy.vh_ext with `vh` every step.
2. Primes `sp_f, sr_f` to `sp_now, sr_now` on frame 0 (fixes cold-start lag on `ideal`
   downhill runs where instant cmd=9 accelerated before `sp_f` converged).
3. Keeps stall-triggered LaunchPulse (`c_fast_arm=7.5`) and gentle downhill braking
   (`dn_dec=2.5`), while allowing `--dn-t2-deg 0` to keep F6f's proven `--dn 5,9,5.0,4.0`
   downhill cap (eliminating Gate 3 speed/stuck regression).
"""
import argparse
import math
from typing import List
import os
import shutil

import torch
from torch import nn

DT = 0.02


class LaunchPulse(nn.Module):
    def __init__(
        self,
        inner,
        vest,
        c_arm: float,
        v_arm: float,
        c_boost: float,
        t_on: float,
        t_off: float,
        tilt_abort: float,
        stair_exit_cmd: float,
        stair_exit_tilt: float,
        steady_n: int,
        pay_thr: float,
        v_heavy: float,
        pf_gate_s: float,
        end_frac: float,
        v_scale: float,
        pay_vmax: float,
        pay_warm: float,
        gov: List[float],
        hold_n: float,
        hold_v: float,
        c_fast_arm: float = 7.5,
        stall_vmin: float = 1.5,
        stall_dv: float = 0.35,
        stall_steps: float = 20.0,
        dn_t2_rad: float = 0.0,
        dn_v2: float = 4.0,
        dn_dec: float = 2.5,
    ):
        super().__init__()
        self.inner = inner
        self.vest = vest
        self.pay_warm: float = float(pay_warm)
        self.register_buffer("vh", torch.zeros(1))
        self.register_buffer("vh_hist", torch.zeros(20))
        self.register_buffer("stall_cnt", torch.zeros(1))
        self.register_buffer("tilt_f", torch.zeros(1))
        self.gov: List[float] = [float(v) for v in gov]
        self.hold_n: float = float(hold_n)
        self.hold_v: float = float(hold_v)
        self.c_fast_arm: float = float(c_fast_arm)
        self.stall_vmin: float = float(stall_vmin)
        self.stall_dv: float = float(stall_dv)
        self.stall_steps: float = float(stall_steps)
        self.dn_t2_rad: float = float(dn_t2_rad)
        self.dn_v2: float = float(dn_v2)
        self.dn_dec_step: float = float(dn_dec) * DT
        self.dn_brake_rad: float = math.radians(5.0)
        self.register_buffer("sp_f", torch.zeros(1))
        self.register_buffer("sr_f", torch.zeros(1))
        self.register_buffer("sp_primed", torch.zeros(1))
        self.register_buffer("slog", torch.zeros(1000, 3))
        self.register_buffer("tilt_n", torch.zeros(1))
        self.c_arm: float = float(c_arm)
        self.v_arm: float = float(v_arm)
        self.c_boost: float = float(c_boost)
        self.n_on: float = float(t_on) / DT
        self.n_off: float = max(1.0, float(t_off) / DT)
        self.tilt_abort: float = float(tilt_abort)
        self.stair_exit_cmd: float = float(stair_exit_cmd)
        self.stair_exit_tilt: float = float(stair_exit_tilt)
        self.steady_n: float = float(steady_n)
        self.pay_thr: float = float(pay_thr)
        self.v_heavy: float = float(v_heavy)
        self.alpha_e: float = DT / (0.35 + DT)
        self.pay_vmax: float = float(pay_vmax)
        self.pf_gate_n: float = float(pf_gate_s) / DT
        self.end_frac: float = float(end_frac)
        self.v_scale: float = float(v_scale)
        self.register_buffer("e_load", torch.zeros(1))
        self.register_buffer("n_valid", torch.zeros(1))
        self.register_buffer("fast_cnt", torch.zeros(1))
        self.register_buffer("heavy", torch.zeros(1))
        self.register_buffer("run_t", torch.zeros(1))
        self.register_buffer("c_prev", torch.zeros(1))
        self.register_buffer("steady", torch.zeros(1))
        self.register_buffer("hist", torch.zeros(6))
        self.register_buffer("primed", torch.zeros(1))
        self.register_buffer("t", torch.full((1,), 1e9))
        self.register_buffer("rearm", torch.full((1,), 1e9))
        self.register_buffer("dlog", torch.zeros(1000, 3))
        self.register_buffer("k", torch.zeros(1))

    @torch.jit.export
    def reset(self):
        self.inner.reset()
        self.vest.reset()
        self.vh.zero_()
        self.vh_hist.zero_()
        self.stall_cnt.zero_()
        self.sp_f.zero_()
        self.sr_f.zero_()
        self.sp_primed.zero_()
        self.tilt_n.zero_()
        self.hist.zero_()
        self.primed.zero_()
        self.t.fill_(1e9)
        self.rearm.fill_(1e9)
        self.k.zero_()
        self.e_load.zero_()
        self.n_valid.zero_()
        self.fast_cnt.zero_()
        self.heavy.zero_()
        self.run_t.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.reshape(360).clone()
        vh = float(self.vest(obs.reshape(1, 360)).reshape(-1)[0])
        self.vh.fill_(vh)
        if bool(x[326:342].abs().max() < 1e-6):
            self.hist.zero_()
            self.vh_hist.zero_()
            self.stall_cnt.zero_()
            self.primed.zero_()
            self.t.fill_(1e9)
            self.rearm.fill_(1e9)
            self.e_load.zero_()
            self.n_valid.zero_()
            self.fast_cnt.zero_()
            self.heavy.zero_()
            self.run_t.zero_()
            self.tilt_n.zero_()
            self.steady.zero_()
            self.sp_f.zero_()
            self.sr_f.zero_()
            self.sp_primed.zero_()
        if self.primed[0] < 0.5:
            self.hist.copy_(x[0:18:3])
            self.vh_hist.fill_(vh)
            self.primed.fill_(1.0)
        vh_04 = float(self.vh_hist[0])
        self.vh_hist.copy_(torch.cat((self.vh_hist[1:], torch.tensor([vh]))))
        c = float(x[15])
        if self.pay_thr > 0.0:
            qr = x[134:150]
            dqj = x[230:246] / 0.05
            al = x[326:342]
            v_wheel = vh
            if abs(c) > 5.5:
                self.fast_cnt.add_(1.0)
            else:
                self.fast_cnt.zero_()
            if (abs(c) <= 5.5 or float(self.fast_cnt[0]) <= 60.0) and v_wheel < self.pay_vmax:
                e_sum = 0.0
                cnt = 0
                for idx in (2, 6, 10, 14):
                    if abs(float(dqj[idx])) < 3.0:
                        e_sum = e_sum + max(0.0, 0.25 * float(al[idx]) - float(qr[idx]))
                        cnt = cnt + 1
                if cnt >= 2:
                    e_now = e_sum / float(cnt)
                    if float(self.n_valid[0]) < 0.5:
                        self.e_load.fill_(e_now)
                    else:
                        self.e_load.copy_(self.e_load + self.alpha_e * (e_now - self.e_load))
                    self.n_valid.add_(1.0)
                    if float(self.n_valid[0]) >= self.pay_warm and float(self.e_load[0]) > self.pay_thr:
                        self.heavy.fill_(1.0)
            if bool(self.heavy[0] > 0.5) and self.v_heavy > 0.0 and c > self.v_heavy:
                c = self.v_heavy
                x[15] = c
        q = x[134:150] + self.inner.q0
        g = x[51:54]
        z = self.inner._wheel_heights(q, g)
        d_fr = float(torch.minimum(z[0], z[1]) - torch.minimum(z[2], z[3]))
        d_lr = float(torch.minimum(z[0], z[2]) - torch.minimum(z[1], z[3]))
        sp_now = float(torch.atan(torch.tensor(d_fr / 0.447)))
        sr_now = float(torch.atan(torch.tensor(d_lr / 0.395)))
        if float(self.sp_primed[0]) < 0.5:
            self.sp_f.fill_(sp_now)
            self.sr_f.fill_(sr_now)
            self.sp_primed.fill_(1.0)
        else:
            self.sp_f.copy_(self.sp_f + 0.04 * (sp_now - self.sp_f))
            self.sr_f.copy_(self.sr_f + 0.04 * (sr_now - self.sr_f))
        sp = float(self.sp_f[0])
        sr = float(self.sr_f[0])
        cap = 1.0e6
        for j in range(3):
            t0 = self.gov[4 * j]
            t1 = self.gov[4 * j + 1]
            if t1 <= t0:
                continue
            a = -sp if j == 0 else (sp if j == 1 else abs(sr))
            if a > t0:
                f_g = min(1.0, (a - t0) / (t1 - t0))
                cj = self.gov[4 * j + 2] + (self.gov[4 * j + 3] - self.gov[4 * j + 2]) * f_g
                if j == 0 and self.dn_t2_rad > t1 and a > t1:
                    f2 = min(1.0, (a - t1) / (self.dn_t2_rad - t1))
                    cj = self.gov[3] + (self.dn_v2 - self.gov[3]) * f2
                if cj < cap:
                    cap = cj
        steep = cap < 1.0e5
        if steep and c > cap:
            c = cap
            x[15] = c
        if self.hold_n > 0.0 and float(self.run_t[0]) < self.hold_n and c > self.hold_v:
            c = self.hold_v
            x[15] = c
        kk = int(self.k[0])
        if kk < 1000:
            self.slog[kk, 0] = sp
            self.slog[kk, 1] = sr
            self.slog[kk, 2] = c
        if abs(c) > 0.3:
            self.run_t.add_(1.0)
        else:
            self.run_t.zero_()
        straight = abs(float(x[16])) < 0.15 and abs(float(x[17])) < 0.15
        v = vh
        self.inner.v_f.fill_(vh)
        # Share learned speed estimate with PushStep2, Guard2, ComboLazy, and GearSwitchLazy
        self.inner.base.vh_ext.fill_(vh)
        self.inner.base.inner.inner.inner.inner.vh_ext.fill_(vh)
        combo = self.inner.base.inner.inner.inner.inner.inner.inner
        combo.vh_ext.fill_(vh)
        combo.sub.vh_ext.fill_(vh)
        combo.sub.low.vh_ext.fill_(vh)
        if abs(c - float(self.c_prev[0])) < 0.01:
            self.steady.add_(1.0)
        else:
            self.steady.zero_()
        self.c_prev.fill_(c)
        stable = bool(self.steady[0] >= self.steady_n)
        if c < self.c_arm or v < self.v_arm:
            self.rearm.add_(1.0)
        else:
            self.rearm.zero_()

        if c >= self.c_arm and c < self.c_fast_arm and straight and (v >= self.stall_vmin) and (v < self.v_arm) and ((v - vh_04) < self.stall_dv):
            self.stall_cnt.add_(1.0)
        else:
            self.stall_cnt.zero_()
        want_pulse = (c >= self.c_fast_arm) or (c >= self.c_arm and bool(self.stall_cnt[0] >= self.stall_steps))

        cb = self.c_boost if c >= 7.0 else min(self.c_boost, 6.2)
        if want_pulse and c < cb and bool(self.heavy[0] < 0.5) and (not steep) and stable and straight and v < self.v_arm and bool(self.t[0] > self.n_on + self.n_off) \
                and bool(self.rearm[0] >= 25.0):
            self.t.zero_()
            self.rearm.zero_()
            self.stall_cnt.zero_()
        tilt0 = (float(x[51]) ** 2 + float(x[52]) ** 2) ** 0.5
        if float(self.tilt_n[0]) < 0.5:
            self.tilt_f.fill_(tilt0)
            self.tilt_n.fill_(1.0)
        else:
            self.tilt_f.copy_(self.tilt_f + 0.038461538 * (tilt0 - self.tilt_f))
        if self.stair_exit_cmd > 0.0 and c >= self.stair_exit_cmd and straight and tilt0 < self.stair_exit_tilt \
                and float(self.tilt_f[0]) < self.stair_exit_tilt:
            self.inner.st_mode.zero_()
        ce = c
        tt = float(self.t[0])
        if tt < self.n_on + self.n_off:
            gx = float(x[51])
            gy = float(x[52])
            tilt = (gx * gx + gy * gy) ** 0.5
            if not straight or c < self.c_arm or (self.tilt_abort > 0.0 and tilt > self.tilt_abort) \
                    or bool(self.heavy[0] > 0.5) or steep or (self.gov[12] > 0.0 and abs(gy) > self.gov[12]):
                self.t.fill_(1e9)
            elif self.end_frac > 0.0 and tt < self.n_on and v / self.v_scale >= self.end_frac * c:
                self.t.fill_(self.n_on)
                ce = max(c, cb)
            elif tt < self.n_on:
                ce = max(c, cb)
            else:
                f = (tt - self.n_on) / self.n_off
                ce = max(c, cb + (c - cb) * f)
            self.t.add_(1.0)

        if self.dn_dec_step > 0.0 and sp < -self.dn_brake_rad:
            prev_ce = float(self.hist[5])
            if ce < prev_ce - self.dn_dec_step:
                ce = prev_ce - self.dn_dec_step

        self.hist.copy_(torch.cat((self.hist[1:], torch.tensor([ce]))))
        x[0:18:3] = self.hist
        out = self.inner(x).reshape(16).clone()
        if self.pf_gate_n > 0.0 and bool(self.run_t[0] > self.pf_gate_n):
            gxs = -float(x[51])
            pch = float(torch.asin(torch.clamp(torch.tensor(-gxs), -1.0, 1.0)))
            wvv = x[230:246] / 0.05
            sp_w = abs(float((wvv[3] + wvv[7] + wvv[11] + wvv[15]) * 0.25)) * 0.086
            if sp_w < 6.0:
                e = 0.0
                if pch > 0.05:
                    e = pch - 0.05
                elif pch < -0.05:
                    e = pch + 0.05
                off = max(-0.6, min(0.6, 8.0 * e)) * (1.0 - float(self.inner.w_st[0]))
                if off != 0.0:
                    for leg in range(4):
                        sg = 1.0 if leg < 2 else -1.0
                        out[leg * 4 + 1] = out[leg * 4 + 1] - sg * (-1.0) * off
                        out[leg * 4 + 2] = out[leg * 4 + 2] - sg * 1.0 * off
        i = int(self.k[0])
        if i < 1000:
            self.dlog[i, 0] = v
            self.dlog[i, 1] = ce
            self.dlog[i, 2] = c
            self.k.add_(1.0)
        if obs.dim() == 2:
            return out.reshape(1, 16)
        return out.reshape(16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--c-arm", type=float, default=3.6)
    ap.add_argument("--c-fast-arm", type=float, default=7.5)
    ap.add_argument("--stall-vmin", type=float, default=1.5)
    ap.add_argument("--stall-dv", type=float, default=0.35)
    ap.add_argument("--stall-s", type=float, default=0.4)
    ap.add_argument("--dn-t2-deg", type=float, default=0.0)
    ap.add_argument("--dn-v2", type=float, default=4.0)
    ap.add_argument("--dn-dec", type=float, default=2.5)
    ap.add_argument("--v-arm", type=float, default=2.0)
    ap.add_argument("--c-boost", type=float, default=8.6)
    ap.add_argument("--t-on", type=float, default=1.2)
    ap.add_argument("--t-off", type=float, default=0.6)
    ap.add_argument("--low-max", type=float, default=-1.0)
    ap.add_argument("--tilt-abort", type=float, default=0.0)
    ap.add_argument("--stair-exit-cmd", type=float, default=0.0)
    ap.add_argument("--stair-exit-tilt", type=float, default=0.34)
    ap.add_argument("--steady-n", type=int, default=0)
    ap.add_argument("--pay-thr", type=float, default=0.0)
    ap.add_argument("--vest", default="sf28/vest/vest.pt")
    ap.add_argument("--pay-warm", type=float, default=20.0)
    ap.add_argument("--dn", default="6,14,6.0,3.5")
    ap.add_argument("--up", default="9,15,6.0,3.0")
    ap.add_argument("--side", default="4,8,6.0,3.0")
    ap.add_argument("--roll-abort", type=float, default=0.0)
    ap.add_argument("--launch-hold-s", type=float, default=0.0)
    ap.add_argument("--hold-v", type=float, default=1.5)
    ap.add_argument("--pay-vmax", type=float, default=3.5)
    ap.add_argument("--v-heavy", type=float, default=0.0)
    ap.add_argument("--pf-gate-s", type=float, default=0.0)
    ap.add_argument("--end-frac", type=float, default=0.0)
    ap.add_argument("--v-scale", type=float, default=1.0)
    ap.add_argument("--gr-r-on", type=float, default=-1.0)
    ap.add_argument("--gr-r-off", type=float, default=-1.0)
    ap.add_argument("--gr-tau", type=float, default=-1.0)
    ap.add_argument("--cmd-gate", type=float, default=-1.0)
    a = ap.parse_args()
    inner = torch.jit.load(os.path.join(a.inp, "final.pt"), map_location="cpu")
    if a.low_max >= 0.0:
        inner._c.setattr("low_max", float(a.low_max))
    if a.cmd_gate >= 0.0:
        inner._c.setattr("cmd_gate", float(a.cmd_gate))
    gr = inner.base.inner.inner.inner.inner.inner.inner.sub
    if a.gr_r_on > 0.0:
        gr._c.setattr("r_on", float(a.gr_r_on))
    if a.gr_r_off > 0.0:
        gr._c.setattr("r_off", float(a.gr_r_off))
    if a.gr_tau > 0.0:
        gr._c.setattr("decay", float(math.exp(-0.02 / a.gr_tau)))
    vest = torch.jit.load(a.vest, map_location="cpu")
    m = torch.jit.script(LaunchPulse(
        inner, vest, a.c_arm, a.v_arm, a.c_boost, a.t_on, a.t_off, a.tilt_abort, a.stair_exit_cmd, a.stair_exit_tilt,
        a.steady_n, a.pay_thr, a.v_heavy, a.pf_gate_s, a.end_frac, a.v_scale, a.pay_vmax, a.pay_warm,
        [(math.radians(v) if i % 4 < 2 else v) for spec in (a.dn, a.up, a.side) for i, v in enumerate(float(t) for t in spec.split(','))] + [math.sin(math.radians(a.roll_abort))],
        a.launch_hold_s / 0.02, a.hold_v,
        c_fast_arm=a.c_fast_arm, stall_vmin=a.stall_vmin, stall_dv=a.stall_dv, stall_steps=a.stall_s / DT,
        dn_t2_rad=math.radians(a.dn_t2_deg) if a.dn_t2_deg > 0.0 else 0.0, dn_v2=a.dn_v2, dn_dec=a.dn_dec,
    ))
    os.makedirs(a.out, exist_ok=True)
    m.save(os.path.join(a.out, "final.pt"))
    shutil.copy(os.path.join(a.inp, "deploy.yaml"), os.path.join(a.out, "deploy.yaml"))
    m2 = torch.jit.load(os.path.join(a.out, "final.pt"))
    m2.reset()
    x = torch.zeros(360); x[246:342] = 0.01; x[53] = -1.0; x[0:18:3] = 5.0
    out = m2(x)
    combo = m2.inner.base.inner.inner.inner.inner.inner.inner
    print("ok", tuple(out.shape), "combo.vh_ext", float(combo.vh_ext[0]), "gsw.vh_ext", float(combo.sub.low.vh_ext[0]))


if __name__ == "__main__":
    main()
