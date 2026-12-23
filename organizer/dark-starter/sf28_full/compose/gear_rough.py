"""Two-gear TorchScript policy switcher with proprioceptive roughness gating.

Like GearSwitch, both `low` and `high` nets run every step and each keeps its own 6-frame action
history (obs[246:342]). Up-shift to `high` requires newest cmd vx >= v_up for n_up consecutive steps
AND peak-hold roughness r < r_off for t_smooth seconds. Roughness r > r_on (or cmd vx < v_dn)
forces a down-shift to `low` with a linear crossfade of `fade` steps.

Roughness signal (ported from Guard):
  e = max(|gy|/gy_n, |wx|/wx_n, |wy|/wy_n, |gx|/gx_n)
  r = max(e, r_prev * exp(-dt / tau_r))
with defaults gy_n=0.21, wx_n=4.4, wy_n=2.6, gx_n=0.20, tau_r=1.0 s.
With rough_enable=False, output is bit-identical to GearSwitch.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class WithReset(nn.Module):
    """Wrap a stateless policy module with a no-op exported reset() method."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    @torch.jit.export
    def reset(self) -> None:
        pass

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.inner(obs)


def load_with_reset(path: str) -> nn.Module:
    """Load a TorchScript module, ensuring an exported reset() method exists."""
    m = torch.jit.load(path, map_location="cpu")
    return m if hasattr(m, "reset") else torch.jit.script(WithReset(m))


class GearRough(nn.Module):
    """Two-gear switcher with Guard-style peak-hold roughness gating."""

    def __init__(
        self,
        low: nn.Module,
        high: nn.Module,
        v_up: float = 8.0,
        v_dn: float = 7.0,
        n_up: int = 3,
        fade: int = 10,
        r_on: float = 1.1,
        r_off: float = 0.7,
        t_smooth: float = 1.0,
        gy_n: float = 0.21,
        wx_n: float = 4.4,
        wy_n: float = 2.6,
        gx_n: float = 0.20,
        tau_r: float = 1.0,
        dt: float = 0.02,
        gyro_scale: float = 0.25,
        rough_enable: bool = True,
    ) -> None:
        super().__init__()
        self.low = low
        self.high = high
        self.v_up: float = float(v_up)
        self.v_dn: float = float(v_dn)
        self.n_up: float = float(n_up)
        self.step_w: float = 1.0 / float(max(1, int(fade)))

        self.rough_enable: bool = bool(rough_enable)
        self.r_on: float = float(r_on)
        self.r_off: float = float(r_off)
        self.dt: float = float(dt)
        self.n_smooth: float = float(max(1, int(round(float(t_smooth) / self.dt))))
        self.gy_n: float = float(gy_n)
        self.wx_n: float = float(wx_n)
        self.wy_n: float = float(wy_n)
        self.gx_n: float = float(gx_n)
        self.decay: float = math.exp(-self.dt / max(float(tau_r), 1e-6))
        self.gyro_scale: float = float(gyro_scale)

        self.register_buffer("hist_low", torch.zeros(6, 16))
        self.register_buffer("hist_high", torch.zeros(6, 16))
        self.register_buffer("cnt", torch.zeros(1))
        self.register_buffer("w", torch.zeros(1))  # 0 = low, 1 = high
        self.register_buffer("primed", torch.zeros(1))
        self.register_buffer("r_peak", torch.zeros(1))
        self.register_buffer("smooth_cnt", torch.zeros(1))
        self.register_buffer("gear_tgt", torch.zeros(1))

    @torch.jit.export
    def reset(self) -> None:
        self.low.reset()
        self.high.reset()
        self.hist_low.zero_()
        self.hist_high.zero_()
        self.cnt.zero_()
        self.w.zero_()
        self.primed.zero_()
        self.r_peak.zero_()
        self.smooth_cnt.zero_()
        self.gear_tgt.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.reshape(1, 360)
        if bool(x[0, 326:342].abs().max() < 1e-6):
            self.reset()
        if self.primed[0] < 0.5:
            la = x[0, 246:342].reshape(6, 16)
            self.hist_low.copy_(la)
            self.hist_high.copy_(la)
            self.primed.fill_(1.0)
        xl = x.clone()
        xl[0, 246:342] = self.hist_low.reshape(-1)
        xh = x.clone()
        xh[0, 246:342] = self.hist_high.reshape(-1)
        a_low = self.low(xl).reshape(1, 16)
        a_high = self.high(xh).reshape(1, 16)

        vx = float(x[0, 15])
        if vx >= self.v_up:
            self.cnt.add_(1.0)
        else:
            self.cnt.zero_()

        tgt = self.w[0]
        if self.rough_enable:
            gx = float(x[0, 51])
            gy = float(x[0, 52])
            wx = float(x[0, 33]) / self.gyro_scale
            wy = float(x[0, 34]) / self.gyro_scale
            e = max(abs(gy) / self.gy_n, abs(wx) / self.wx_n, abs(wy) / self.wy_n, abs(gx) / self.gx_n)
            r = max(e, float(self.r_peak[0]) * self.decay)
            self.r_peak.fill_(r)
            if r < self.r_off:
                self.smooth_cnt.add_(1.0)
            else:
                self.smooth_cnt.zero_()
            if vx < self.v_dn or r > self.r_on:
                self.gear_tgt.zero_()
            elif bool(self.cnt[0] >= self.n_up) and bool(self.smooth_cnt[0] >= self.n_smooth):
                self.gear_tgt.fill_(1.0)
            tgt = self.gear_tgt[0]
        else:
            if vx < self.v_dn:
                tgt = torch.zeros_like(self.w[0])
            elif bool(self.cnt[0] >= self.n_up):
                tgt = torch.ones_like(self.w[0])

        self.w.copy_(torch.clamp(self.w + torch.clamp(tgt - self.w, -self.step_w, self.step_w), 0.0, 1.0))
        out = (1.0 - self.w) * a_low + self.w * a_high

        # Each net keeps its own action history (what it would have done); the blended mix is not fed back
        self.hist_low.copy_(torch.cat((self.hist_low[1:], a_low), 0))
        self.hist_high.copy_(torch.cat((self.hist_high[1:], a_high), 0))
        if obs.dim() == 1:
            return out.reshape(16)
        return out
