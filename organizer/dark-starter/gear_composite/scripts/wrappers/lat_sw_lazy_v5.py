"""Lazy active-only command-switched policy v4.

Changes vs v3:
- Keeps frozen lateral net (0 std_param) and `abs(vh_ext) < vh_gate` (1.8 m/s) for
  wz-triggered turns (blocking high-speed lateral snatches).
- Allows emergency lateral steps from PushStep2 (`|vy| > 0.25`) up to
  `abs(vh_ext) < vh_vy_gate` (3.0 m/s, with existing `v_wheel < enter_v`) so
  high-speed braking roll-catches work cleanly.
"""
import os
import shutil
import tempfile
import torch
import yaml
from torch import nn


class LatWrapLazy(nn.Module):
    def __init__(self, inner, kd_lat, kd_sub, kp, scale, comp: bool, sg: float = 1.0):
        super().__init__()
        self.sg = sg
        self.inner = inner
        self.comp = comp
        self.register_buffer("hist", torch.zeros(25, 60))
        self.register_buffer("primed", torch.zeros(1))
        self.register_buffer("last", torch.zeros(16))
        leg = torch.tensor([i % 4 != 3 for i in range(16)])
        self.register_buffer("leg", leg)
        g = torch.zeros(16)
        g[leg] = (kd_lat[leg] - kd_sub[leg]) / (kp[leg] * scale[leg])
        self.register_buffer("g", g)
        r = torch.ones(16)
        r[~leg] = kd_lat[~leg] / kd_sub[~leg]
        self.register_buffer("r", r)

    @torch.jit.export
    def reset(self):
        self.hist.zero_()
        self.primed.zero_()
        self.last.zero_()

    def _push_frame(self, obs: torch.Tensor, last_act: torch.Tensor):
        x = obs.reshape(-1)
        parts = []
        o = 0
        for d in [3, 3, 3, 16, 16, 16, 3]:
            blk = x[o:o + 6 * d].reshape(6, d)
            parts.append(blk[5])
            o += 6 * d
        if self.sg != 1.0:
            t = torch.clamp((parts[0][0].abs() - 0.2) / 0.2, 0.0, 1.0)
            parts[0] = torch.cat([parts[0][:2], torch.clamp(parts[0][2:3] * (self.sg + (1.0 - self.sg) * t), -1.5, 1.5)])
        parts[5] = last_act
        f = torch.cat(parts)
        if self.primed[0] < 0.5:
            self.hist.copy_(f.unsqueeze(0).expand(25, 60))
            self.primed.fill_(1.0)
        else:
            self.hist.copy_(torch.cat([self.hist[1:], f.unsqueeze(0)], 0))
        return parts[4]

    @torch.jit.export
    def update_only(self, obs: torch.Tensor, applied: torch.Tensor) -> None:
        self._push_frame(obs, applied.reshape(-1))
        self.last.copy_(applied.reshape(-1))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        dq_obs = self._push_frame(obs, self.last)
        flat = []
        o = 0
        for d in [3, 3, 3, 16, 16, 16, 3]:
            flat.append(self.hist[:, o:o + d].reshape(-1))
            o += d
        a = self.inner(torch.cat(flat).unsqueeze(0)).reshape(-1)
        self.last.copy_(a)
        if self.comp:
            dq = dq_obs / 0.05
            vt = torch.clamp(5.0 * a, -36.0, 36.0)
            a_leg = a - self.g * dq
            a_wh = (dq + self.r * (vt - dq)) / 5.0
            a = torch.where(self.leg, a_leg, a_wh)
        return a.unsqueeze(0)


class ComboLazy(nn.Module):
    def __init__(
        self,
        sub,
        lat,
        vy_max: float,
        wz_max: float,
        turn_vx: float = 0.5,
        enter_v: float = 1.5,
        vh_gate: float = 1.8,
        vh_vy_gate: float = 3.0,
    ):
        super().__init__()
        self.turn_vx = float(turn_vx)
        self.enter_v = float(enter_v)
        self.vh_gate = float(vh_gate)
        self.vh_vy_gate = float(vh_vy_gate)
        self.sub = sub
        self.lat = lat
        self.vy_max = float(vy_max)
        self.wz_max = float(wz_max)
        self.register_buffer("sub_last", torch.zeros(6, 16))
        self.register_buffer("primed", torch.zeros(1))
        self.register_buffer("mode", torch.zeros(1))
        self.register_buffer("hold", torch.zeros(1))
        self.register_buffer("w", torch.zeros(1))
        self.register_buffer("foreign", torch.zeros(6))
        self.register_buffer("v_est", torch.zeros(1))
        self.register_buffer("vh_ext", torch.zeros(1))

    @torch.jit.export
    def reset(self):
        self.sub.reset()
        self.lat.reset()
        self.sub_last.zero_()
        self.foreign.zero_()
        self.v_est.zero_()
        self.vh_ext.zero_()
        self.primed.zero_()
        self.mode.zero_()
        self.hold.zero_()
        self.w.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        vx = obs[0, 15]
        vy = obs[0, 16]
        wz = obs[0, 17]
        want = ((vy.abs() > 0.15) & (vx.abs() < 2.0)) | ((wz.abs() > 0.15) & (vx.abs() < self.turn_vx))
        dq = obs[0, 9 * 6 + 16 * 6:9 * 6 + 32 * 6].reshape(6, 16)[5] / 0.05
        v_wheel = (dq[3::4].abs().mean()) * 0.086
        self.v_est.copy_(torch.maximum(vx.abs().reshape(1), self.v_est - 0.06))
        if bool(vy.abs() > 0.25):
            vh_lim = self.vh_vy_gate
        elif bool(vx.abs() >= 1.5):
            vh_lim = min(self.vh_gate, 1.2)
        else:
            vh_lim = self.vh_gate
        can_enter = bool(self.mode[0] > 0.5) or (
            bool(v_wheel < self.enter_v) and bool(self.vh_ext[0].abs() < vh_lim)
        )
        if bool(want) and can_enter:
            self.mode.fill_(1.0)
            self.hold.fill_(15.0)
        elif self.hold[0] > 0:
            self.hold.sub_(1.0)
        else:
            self.mode.fill_(0.0)
        tgt = self.mode[0]
        step = torch.tensor(0.1)
        self.w.copy_(torch.clamp(self.w + torch.clamp(tgt - self.w, -step, step), 0.0, 1.0))
        self.foreign.copy_(torch.cat([self.foreign[1:], (self.w > 0).float()]))
        wv_f = float(self.w[0])

        xl = obs.clone()
        c = xl[0, 0:18].reshape(6, 3)
        c[:, 1] = torch.clamp(c[:, 1], -self.vy_max, self.vy_max)
        c[:, 2] = torch.clamp(c[:, 2], -self.wz_max, self.wz_max)
        xl[0, 0:18] = c.reshape(-1)

        if wv_f <= 1e-4:
            x = obs.clone()
            la = x[0, 9 * 6 + 32 * 6:9 * 6 + 48 * 6].reshape(6, 16)
            m = (self.foreign > 0).unsqueeze(1)
            x[0, 9 * 6 + 32 * 6:9 * 6 + 48 * 6] = torch.where(m, self.sub_last, la).reshape(-1)
            out = self.sub(x)
            self.sub_last.copy_(torch.cat([self.sub_last[1:], out.reshape(1, 16)], 0))
            self.lat.update_only(xl, out)
            return out
        elif wv_f >= 1.0 - 1e-4:
            out = self.lat(xl)
            self.sub_last.copy_(torch.cat([self.sub_last[1:], out.reshape(1, 16)], 0))
            return out
        else:
            x = obs.clone()
            la = x[0, 9 * 6 + 32 * 6:9 * 6 + 48 * 6].reshape(6, 16)
            m = (self.foreign > 0).unsqueeze(1)
            x[0, 9 * 6 + 32 * 6:9 * 6 + 48 * 6] = torch.where(m, self.sub_last, la).reshape(-1)
            a_sub = self.sub(x)
            self.sub_last.copy_(torch.cat([self.sub_last[1:], a_sub.reshape(1, 16)], 0))
            a_lat = self.lat(xl)
            return (1.0 - self.w) * a_sub + self.w * a_lat


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--lat", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--turn_vx", type=float, default=0.5)
    ap.add_argument("--enter_v", type=float, default=1.5)
    ap.add_argument("--vh_gate", type=float, default=1.8)
    ap.add_argument("--vh_vy_gate", type=float, default=3.0)
    ap.add_argument("--spin_gain", type=float, default=1.0)
    a = ap.parse_args()
    out, LAT, SUB = a.out, a.lat, a.sub
    dl, ds = [yaml.safe_load(open(p + "/deploy.yaml")) for p in (LAT, SUB)]
    T = lambda v: torch.tensor(v, dtype=torch.float32)
    sc = []
    for k in ("FL", "FR", "RL", "RR"):
        sc += dl["actions"]["Pos_" + k]["scale"] + [5.0]
    lat_frozen = torch.jit.freeze(torch.jit.load(LAT + "/final.pt", map_location="cpu").eval())
    with tempfile.NamedTemporaryFile(suffix=".pt") as tf:
        lat_frozen.save(tf.name)
        lat_clean = torch.jit.load(tf.name, map_location="cpu").eval()
    lat = LatWrapLazy(
        lat_clean, T(dl["damping"]), T(ds["damping"]),
        T(dl["stiffness"]).clamp(min=1), T(sc), True, a.spin_gain,
    )
    tw = ds["twist_command"]
    m = torch.jit.script(
        ComboLazy(
            torch.jit.load(SUB + "/final.pt", map_location="cpu"), lat,
            float(max(map(abs, tw["lin_vel_y"]))), float(max(map(abs, tw["ang_vel_z"]))),
            a.turn_vx, a.enter_v, a.vh_gate, a.vh_vy_gate,
        )
    )
    os.makedirs(out, exist_ok=True)
    m.save(out + "/final.pt")
    shutil.copy(SUB + "/deploy.yaml", out)
    shutil.copy(SUB + "/agent.yaml", out)
    print(f"ok (lat frozen, vh_gate={a.vh_gate}, vh_vy_gate={a.vh_vy_gate})")
