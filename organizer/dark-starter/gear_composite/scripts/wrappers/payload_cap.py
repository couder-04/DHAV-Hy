#!/usr/bin/env python3
"""Payload-aware speed cap (outermost wrapper): detects a carried load while standing and caps the forward command.

Legs are PD position controlled, so a load shows up as a steady calf tracking error e = q_target - q = tau / kp.
q_target = default + 0.25 * action (calf action scale), q_rel = q - default (obs 134:150 newest frame, scale 1),
last action newest frame at obs 326:342. Measured at standstill on the bench (roll gear R5): calf torque 4.5-5.1 N m
unloaded, 8.8 N m with 10 kg (e = 0.12 vs 0.22 rad at kp 40).

While standing (|command| < 0.05 and every wheel slower than 1 rad/s) for `settle_s`, e is low-passed (tau_s) and
the load flag is updated: heavy when e > thr. The flag is latched while moving. When heavy, the forward command in
all 6 frames is clamped to `v_heavy` so the gearbox never hands a loaded robot to the sprint net.

    python payload_cap.py IN_DIR OUT_DIR [--thr 0.165 --v_heavy 7.0 --settle_s 1.0 --tau_s 0.4]
"""
import argparse
import os
import shutil

import torch
from torch import nn

DT = 0.02


class PayloadCap(nn.Module):
    def __init__(self, inner, thr: float, v_heavy: float, settle_s: float, tau_s: float, acc: float = 1e9, acc_heavy: float = 1e9):
        super().__init__()
        self.inner = inner
        self.thr: float = float(thr)
        self.v_heavy: float = float(v_heavy)
        self.settle_n: float = float(settle_s) / DT
        self.alpha: float = DT / (float(tau_s) + DT)
        self.dt: float = DT
        self.acc: float = float(acc)            # max rise rate of the forward command (m/s per s), unloaded
        self.acc_heavy: float = float(acc_heavy)  # same with a detected load
        self.register_buffer("vcmd", torch.zeros(1))
        self.register_buffer("still", torch.zeros(1))
        self.register_buffer("e", torch.zeros(1))
        self.register_buffer("heavy", torch.zeros(1))

    @torch.jit.export
    def reset(self):
        self.inner.reset()
        self.still.zero_()
        self.e.zero_()
        self.heavy.zero_()
        self.vcmd.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.reshape(1, 360).clone()
        if bool(x[0, 326:342].abs().max() < 1e-6):
            self.reset()
        cmd = x[0, 15:18]
        wv = x[0, 230:246] / 0.05
        wheels = torch.stack((wv[3], wv[7], wv[11], wv[15])).abs().max()
        if bool(cmd.abs().max() < 0.05) and bool(wheels < 1.0):
            self.still.add_(1.0)
        else:
            self.still.zero_()
        if bool(self.still[0] >= self.settle_n):
            qr = x[0, 134:150]
            a = x[0, 326:342]
            e_now = ((0.25 * a[2] - qr[2]) + (0.25 * a[6] - qr[6]) + (0.25 * a[10] - qr[10]) + (0.25 * a[14] - qr[14])) * 0.25
            self.e.copy_(self.e + self.alpha * (e_now - self.e))
            if bool(self.still[0] >= self.settle_n * 1.5):
                self.heavy.fill_(1.0 if bool(self.e[0] > self.thr) else 0.0)
        heavy = bool(self.heavy[0] > 0.5)
        if heavy:
            x[0, 0:18:3] = torch.clamp(x[0, 0:18:3], max=self.v_heavy)
        # forward-command rise limit (launch pitch scales with acceleration); falling commands pass straight through
        acc = self.acc_heavy if heavy else self.acc
        if acc < 1e8:
            v_in = float(x[0, 15])
            v_prev = float(self.vcmd[0])
            v_out = v_in if v_in <= v_prev else min(v_in, v_prev + acc * self.dt)
            self.vcmd.fill_(v_out)
            if v_out < v_in:
                x[0, 0:18:3] = torch.clamp(x[0, 0:18:3], max=v_out)
        out = self.inner(x.reshape(obs.shape))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--thr", type=float, default=0.165); ap.add_argument("--v_heavy", type=float, default=7.0)
    ap.add_argument("--settle_s", type=float, default=1.0); ap.add_argument("--tau_s", type=float, default=0.4)
    ap.add_argument("--acc", type=float, default=1e9); ap.add_argument("--acc_heavy", type=float, default=1e9)
    a = ap.parse_args()
    inner = torch.jit.load(os.path.join(a.inp, "final.pt"))
    m = torch.jit.script(PayloadCap(inner, a.thr, a.v_heavy, a.settle_s, a.tau_s, a.acc, a.acc_heavy))
    os.makedirs(a.out, exist_ok=True)
    m.save(os.path.join(a.out, "final.pt"))
    shutil.copy(os.path.join(a.inp, "deploy.yaml"), os.path.join(a.out, "deploy.yaml"))
    m.reset(); x = torch.zeros(360); x[246:342] = 0.01
    print("ok", tuple(m(x).shape))


if __name__ == "__main__":
    main()
