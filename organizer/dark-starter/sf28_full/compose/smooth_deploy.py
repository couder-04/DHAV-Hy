#!/usr/bin/env python3
"""TorchScript deploy wrapper adding forward-command slew and standstill wheel hold.

1. Forward-command (vx) slew: limits accel/decel to +4.5 / -6.0 m/s^2 (+0.09 / -0.12 per 0.02 s step),
   maintaining a 6-frame command history and overwriting cmd[0:18].
2. Standstill hold (as in standhold_wrap.py): after 20 idle raw-cmd steps (all |cmd| < 0.05) with
   wheel rim speed < 0.3 m/s, fades wheel targets to 0 while feeding the inner policy its own actions.

    python smooth_deploy.py IN_DIR OUT_DIR [--no_slew] [--no_hold]
"""
import argparse
import os
import shutil

import torch
from torch import nn

DT, ACC_UP, ACC_DN, R_WHEEL = 0.02, 4.5, 6.0, 0.086


class SmoothDeploy(nn.Module):
    def __init__(
        self, inner: nn.Module, use_slew: bool = True, use_hold: bool = True,
        n_on: int = 20, v_on: float = 0.3, cmd_eps: float = 0.05,
        acc_up: float = ACC_UP, acc_dn: float = ACC_DN, slew_max: float = 1e9,
    ):
        super().__init__()
        self.inner = inner
        self.use_slew: bool = bool(use_slew)
        self.use_hold: bool = bool(use_hold)
        self.dv_up: float = float(acc_up) * DT
        self.dv_dn: float = float(acc_dn) * DT
        self.slew_max: float = float(slew_max)   # raw vx at or above this is passed through (full-stick dash)
        self.n_on, self.v_on, self.cmd_eps = int(n_on), float(v_on), float(cmd_eps)
        self.register_buffer("vs", torch.zeros(1))
        self.register_buffer("cmd_hist", torch.zeros(6, 3))
        self.register_buffer("cnt", torch.zeros(1))
        self.register_buffer("w", torch.zeros(1))
        self.register_buffer("own", torch.zeros(6, 16))
        self.register_buffer("primed", torch.zeros(1))

    def _reset_local(self) -> None:
        self.vs.zero_(); self.cmd_hist.zero_()
        self.cnt.zero_(); self.w.zero_(); self.own.zero_(); self.primed.zero_()

    @torch.jit.export
    def reset(self) -> None:
        self._reset_local()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        squeeze = obs.dim() == 1
        obs2 = obs.reshape(1, 360)
        if bool(obs2[0, 326:342].abs().max() < 1e-6):
            self.reset()

        x = obs2.clone()
        raw_cmd = obs2[0, 15:18]
        if self.use_slew:
            dv = torch.clamp(raw_cmd[0:1] - self.vs, -self.dv_dn, self.dv_up)
            self.vs.copy_(self.vs + dv)
            if bool(raw_cmd[0] >= self.slew_max):
                self.vs.copy_(raw_cmd[0:1])
            fed = torch.cat((self.vs, raw_cmd[1:3]), 0)
            self.cmd_hist.copy_(torch.cat((self.cmd_hist[1:], fed.unsqueeze(0)), 0))
            x[0, 0:18] = self.cmd_hist.reshape(-1)

        if self.use_hold and bool(self.primed[0] > 0.5) and bool(self.w[0] > 0.0):
            la = x[0, 246:342].reshape(6, 16)
            la[:, 3::4] = self.own[:, 3::4]
            x[0, 246:342] = la.reshape(-1)

        a = self.inner(x)
        out = a
        if self.use_hold:
            self.own.copy_(torch.cat((self.own[1:], a.reshape(1, 16)), 0))
            self.primed.fill_(1.0)
            dq = obs2[0, 230:246] / 0.05
            v_wheel = dq[3::4].abs().mean() * 0.086
            if bool(raw_cmd.abs().max() < self.cmd_eps):
                self.cnt.copy_(self.cnt + 1.0)
            else:
                self.cnt.zero_()
            on = bool(self.cnt[0] >= float(self.n_on)) and bool(v_wheel < self.v_on)
            tgt = 1.0 if on else 0.0
            step = 0.05 if on else 0.2
            self.w.copy_(torch.clamp(self.w + torch.clamp(torch.full_like(self.w, tgt) - self.w, -step, step), 0.0, 1.0))
            if bool(self.w[0] > 0.0):
                out = a.clone()
                out[0, 3::4] = (1.0 - self.w[0]) * a[0, 3::4]

        return out.reshape(16) if squeeze else out


class SmoothDeployWithReset(SmoothDeploy):
    @torch.jit.export
    def reset(self) -> None:
        self._reset_local()
        self.inner.reset()


def wrap_policy(inner: nn.Module, use_slew: bool = True, use_hold: bool = True,
                acc_up: float = ACC_UP, acc_dn: float = ACC_DN, slew_max: float = 1e9) -> SmoothDeploy:
    cls = SmoothDeployWithReset if hasattr(inner, "reset") else SmoothDeploy
    return cls(inner, use_slew=use_slew, use_hold=use_hold, acc_up=acc_up, acc_dn=acc_dn, slew_max=slew_max)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--no_slew", action="store_true"); ap.add_argument("--no_hold", action="store_true")
    ap.add_argument("--acc_up", type=float, default=ACC_UP); ap.add_argument("--acc_dn", type=float, default=ACC_DN)
    ap.add_argument("--slew_max", type=float, default=1e9)
    args = ap.parse_args()

    inner = torch.jit.load(os.path.join(args.inp, "final.pt"))
    m = torch.jit.script(wrap_policy(inner, use_slew=not args.no_slew, use_hold=not args.no_hold,
                                     acc_up=args.acc_up, acc_dn=args.acc_dn, slew_max=args.slew_max))
    os.makedirs(args.out, exist_ok=True)
    out_pt = os.path.join(args.out, "final.pt")
    m.save(out_pt)
    for f in ("deploy.yaml", "agent.yaml"):
        src = os.path.join(args.inp, f)
        if os.path.isfile(src):
            shutil.copy(src, os.path.join(args.out, f))

    ref = torch.jit.load(os.path.join(args.inp, "final.pt"))
    chk_noslew = m if args.no_slew else torch.jit.script(
        wrap_policy(torch.jit.load(os.path.join(args.inp, "final.pt")), use_slew=False, use_hold=not args.no_hold)
    )
    if hasattr(ref, "reset"):
        ref.reset()
    chk_noslew.reset()
    torch.manual_seed(0)
    max_diff = 0.0
    for i in range(200):
        o = torch.randn(1, 360) * 0.3
        o[0, 15] = 3.0
        if i == 0:
            o[0, 246:342] = 0.0
        max_diff = max(max_diff, float((ref(o.clone()) - chk_noslew(o.clone())).abs().max()))
    print("no-slew vx=3.0 max |diff|:", max_diff, "->", out_pt)

    chk_slew = m if not args.no_slew else torch.jit.script(
        wrap_policy(torch.jit.load(os.path.join(args.inp, "final.pt")), use_slew=True, use_hold=not args.no_hold)
    )
    chk_slew.reset()
    for i in range(10):
        o = torch.zeros(1, 360)
        o[0, 15] = 9.0
        if i > 0:
            o[0, 326:342] = 0.1
        chk_slew(o)
    print("fed vx after 10 steps to 9.0:", float(chk_slew.cmd_hist[5, 0]))


if __name__ == "__main__":
    main()
