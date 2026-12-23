"""Combined policy: base (merged_v3 router, sprint disabled) below ~3 m/s + fast hybrid-gait trot above.

Deploy file = OUR observation layout (10 frames, term-major) with HIS PD gains (leg kd 1.15 / 0.2 / 0.05, wheel kd 0.9):
his mid-speed trot only starts with his low leg damping (under our kd 1.0 it rolls at 2.55 m/s forever, and a target shim
cannot remove damping inside the 20 ms step). Our base is the one adapted (merged/hg_adapter.py idea, reversed):
  * legs: target += (kd_file - kd_trained) dq / kp so it feels its trained kd 1.0;
  * wheels: 0.9 (w_t' - w) == 0.5 (w_t - w);
  * each network sees ITS OWN raw outputs as the last-action term while it drives (the applied, blended action otherwise),
    so neither correction ever shows up in a network's action history.
His network gets the newest 6 frames and a 45 rad/s wheel clip (as trained). Both run every step (his standstill gyro /
payload calibration happens at the start as he expects).

Switching (BASE -> HG -> BASE), parameters in p (combo_configure.py):
  arm   : command vx >= REQ_V, |vy| < LAT_MAX, |wz| < TURN_MAX, measured speed >= ARM_V, tilt < ARM_TILT, ARM_STEPS in a row
  drive : his command = operator command clipped to HG_VMAX (below his 8 m/s gallop shift; the gallop self-collides)
          and to HG_VMAX_PL if a load is estimated mid-run; with a load estimated (>= PL_MAX) he never arms
          (10 kg braking hand-backs fell / scraped the knee): a loaded robot stays on our validated base
  back  : operator below BACK_CMD, his gearbox back in its ROLLING network (wheels on the ground, rim speed is real), and
          he has FINISHED braking: rim speed within BACK_TOL of the operator's command (capped 0..3), tilt < BACK_TILT, for
          BACK_STEPS (a take-over while he still brakes at ~5 m/s^2, nose down, tipped the base over with 3-5 kg); after
          BACK_MAXWAIT steps (inside his 3.5 s "recently fast" window, before his stair mode can engage) any rolling,
          level state hands back; or he never left rolling after
          STALL_STEPS (base rolls better; COOL_STEPS before re-arming); or a reverse / strong lateral command.
          (Speed estimates are useless in his trot: our base estimator never saw a trot and the wheels skid / lift.)
  blend : BLEND_STEPS linear cross-fade of the applied actions
Arming speed = max(base estimator vx, median wheel rim speed) while our base rolls (both are valid there).
While he drives, our base is shown min(3, max(rim speed, operator)) as its command so its slew is at the real speed at
the hand-back.
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

DIMS = (3, 3, 3, 16, 16, 16, 3)
P_NAMES = ["REQ_V", "ARM_V", "ARM_STEPS", "ARM_TILT", "LAT_MAX", "TURN_MAX", "HG_VMAX", "HG_VMAX_PL", "PL_MAX",
           "BACK_CMD", "BACK_V", "BACK_STEPS", "STALL_STEPS", "COOL_STEPS", "BLEND_STEPS", "ENABLED",
           "BACK_TOL", "BACK_TILT", "BACK_MAXWAIT", "BACK_MIN"]
P_DEFAULT = [3.2, 2.4, 5.0, 10.0, 0.15, 0.6, 7.9, 6.0, 6.3,
             3.0, 2.7, 10.0, 200.0, 250.0, 5.0, 1.0,
             0.4, 8.0, 120.0, 90.0]


def corr_vector(kd_trained, kd_file) -> torch.Tensor:
    scale = (0.125, 0.25, 0.25)
    c = torch.zeros(16)
    for leg in range(4):
        for j in range(3):
            c[4 * leg + j] = (kd_file[j] - kd_trained[j]) / 40.0 / scale[j]
    return c


class Combo(nn.Module):
    def __init__(self, base: torch.jit.ScriptModule, hg: torch.jit.ScriptModule, h_in: int = 10, h_hg: int = 6,
                 kd_base=(1.0, 1.0, 1.0), wkd_base: float = 0.5, kd_file=(1.15, 0.2, 0.05), wkd_file: float = 0.9,
                 hg_wclip: float = 45.0, emu: float = 1.0):
        super().__init__()
        self.base = base
        self.hg = hg
        self.h_in = h_in
        self.h_hg = h_hg
        self.register_buffer("p", torch.tensor(P_DEFAULT))
        self.register_buffer("corr_b", emu * corr_vector(kd_base, kd_file))  # base: target shift per rad/s; emu < 1 = partial
        self.wgain_b = float(wkd_base / wkd_file)
        self.hg_wclip = float(hg_wclip / 5.0)
        wm = torch.zeros(16)
        wm[3::4] = 1.0
        self.register_buffer("wmask", wm)
        idx = []
        off = 0
        for d in DIMS:
            idx.append(torch.arange(off + (h_in - h_hg) * d, off + h_in * d))
            off += h_in * d
        self.register_buffer("idx_hg", torch.cat(idx))
        self.la_off = 3 * h_in * 3 + 2 * h_in * 16
        self.dq_off = 3 * h_in * 3 + 1 * h_in * 16
        self.la_b = torch.zeros(1, h_in, 16)          # base's own last-action history
        self.la_h = torch.zeros(1, h_hg, 16)          # his own last-action history
        self.pend_b = torch.zeros(1, 16)
        self.pend_h = torch.zeros(1, 16)
        self.mode = torch.zeros(1)                    # 0 base, 1 hg
        self.w = torch.zeros(1)                       # his share of the applied action
        self.cnt = torch.zeros(1)
        self.t_hg = torch.zeros(1)
        self.v_meas = torch.zeros(1)
        self.cool = torch.zeros(1)
        self.t_slow = torch.zeros(1)
        self.n_switch = torch.zeros(1)

    def _reset(self, b: int, dev: torch.device):
        self.la_b = torch.zeros(b, self.h_in, 16, device=dev)
        self.la_h = torch.zeros(b, self.h_hg, 16, device=dev)
        self.pend_b = torch.zeros(b, 16, device=dev)
        self.pend_h = torch.zeros(b, 16, device=dev)
        self.mode = torch.zeros(b, device=dev)
        self.w = torch.zeros(b, device=dev)
        self.cnt = torch.zeros(b, device=dev)
        self.t_hg = torch.zeros(b, device=dev)
        self.v_meas = torch.zeros(b, device=dev)
        self.cool = torch.zeros(b, device=dev)
        self.t_slow = torch.zeros(b, device=dev)

    def _with_la(self, obs: torch.Tensor, hist: torch.Tensor, h: int) -> torch.Tensor:
        b = obs.shape[0]
        lo = 3 * h * 3 + 2 * h * 16
        return torch.cat([obs[:, :lo], hist.reshape(b, h * 16), obs[:, lo + h * 16:]], dim=1)

    def _with_cmd_vx(self, obs: torch.Tensor, vx: torch.Tensor, h: int) -> torch.Tensor:
        b = obs.shape[0]
        c = obs[:, 0:3 * h].reshape(b, h, 3)
        c = torch.cat([vx.view(b, 1, 1).expand(b, h, 1), c[:, :, 1:3]], dim=2)
        return torch.cat([c.reshape(b, 3 * h), obs[:, 3 * h:]], dim=1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        if self.mode.shape[0] != b:
            self._reset(b, obs.device)
        p = self.p
        h = self.h_in
        newest_la = obs[:, self.la_off + (h - 1) * 16:self.la_off + h * 16]
        fresh = newest_la.abs().sum(dim=1) == 0.0
        z = torch.zeros_like(self.mode)
        # advance both own-action histories by what each "would have seen" last step
        la_b = torch.cat([self.la_b[:, 1:, :], self.pend_b.unsqueeze(1)], dim=1)
        la_h = torch.cat([self.la_h[:, 1:, :], self.pend_h.unsqueeze(1)], dim=1)
        la_b = torch.where(fresh.view(b, 1, 1), torch.zeros_like(la_b), la_b)
        la_h = torch.where(fresh.view(b, 1, 1), torch.zeros_like(la_h), la_h)
        self.la_b = la_b
        self.la_h = la_h
        self.mode = torch.where(fresh, z, self.mode)
        self.w = torch.where(fresh, z, self.w)
        self.cnt = torch.where(fresh, z, self.cnt)
        self.t_hg = torch.where(fresh, z, self.t_hg)
        self.cool = torch.where(fresh, z, self.cool)

        vx_u, vy_u, wz_u = obs[:, 3 * h - 3], obs[:, 3 * h - 2], obs[:, 3 * h - 1]
        grav = obs[:, 3 * h * 2:3 * h * 3].reshape(b, h, 3)[:, -1, :]
        tilt = torch.rad2deg(torch.atan2(torch.sqrt(grav[:, 0] ** 2 + grav[:, 1] ** 2), -grav[:, 2]))
        dq = obs[:, self.dq_off + (h - 1) * 16:self.dq_off + h * 16] / 0.05

        # --- base (our router, sprint disabled), on its own action history; while he drives it is shown the real speed
        v_rim = torch.median(dq[:, 3::4] * 0.086, dim=1).values
        vb_cmd = torch.clamp(torch.maximum(v_rim, torch.clamp(vx_u, max=3.0)), min=0.0, max=3.0)
        obs_b = self._with_la(obs, la_b, h)
        obs_b = torch.where((self.mode > 0.5).view(b, 1), self._with_cmd_vx(obs_b, vb_cmd, h), obs_b)
        a_b = self.base(obs_b)
        v_est = self.base.v_b
        v_meas = torch.maximum(v_est, v_rim)
        self.v_meas = v_meas
        pl = self.base.pl_avg

        # --- his network, newest 6 frames, his command (clipped below his gallop), his own action history
        loaded = pl >= p[8]
        vmax = torch.where(loaded, p[7].expand_as(vx_u), p[6].expand_as(vx_u))
        # while he drives, a reverse or strong sideways command means "stop first": he brakes to a stand, then hands back
        # (an immediate hand-back at sprint speed fell)
        stop_first = (self.mode > 0.5) & ((vx_u < 0.0) | (vy_u.abs() >= 0.3))
        vx_h = torch.where(stop_first, torch.zeros_like(vx_u), torch.minimum(vx_u, vmax))
        obs_h = obs[:, self.idx_hg]
        obs_h = self._with_cmd_vx(obs_h, vx_h, self.h_hg)
        obs_h = self._with_la(obs_h, la_h, self.h_hg)
        a_h = self.hg(obs_h).reshape(b, 16)
        rolling_gear = self.hg.base.inner.inner.inner.inner.inner.inner.sub.low.w[0] < 0.05     # his roll net drives

        # --- switching
        one = torch.ones_like(self.mode)
        mode = self.mode.clone()
        cnt = self.cnt.clone()
        self.cool = torch.clamp(self.cool - 1.0, min=0.0)
        arm_ok = (mode < 0.5) & (self.cool <= 0.0) & (~loaded) & (vx_u >= p[0]) & (vy_u.abs() < p[4]) & (wz_u.abs() < p[5]) & (v_meas >= p[1]) & (tilt < p[3]) & (p[15] > 0.5)
        cnt = torch.where(mode < 0.5, torch.where(arm_ok, cnt + 1.0, z), cnt)
        go = (mode < 0.5) & (cnt >= p[2])
        mode = torch.where(go, one, mode)
        cnt = torch.where(go, z, cnt)
        self.t_hg = torch.where(mode > 0.5, self.t_hg + 1.0, z)
        in_h = (mode > 0.5) & (~go)
        want_slow = in_h & ((vx_u < p[9]) | stop_first)
        self.t_slow = torch.where(want_slow, self.t_slow + 1.0, z)
        settled = (v_rim - torch.clamp(vx_h, min=0.0, max=3.0)).abs() <= p[16]
        level = tilt < p[17]
        # BACK_MIN: braking hard from 6-8 m/s he nearly locks the wheels, so the rim reads ~0 at a true ~3 m/s and "settled"
        # is fooled; a stop is handed back only after BACK_MIN steps of slowing (he brakes to ~a stand by then)
        slow = want_slow & rolling_gear & level & (self.t_slow >= p[19]) & (settled | (self.t_slow >= p[18]))
        cnt = torch.where(in_h, torch.where(slow, cnt + 1.0, z), cnt)
        # stall = he never got going although the operator still asks for speed. NOT during a requested stop: braking from
        # ~6-7 m/s his gearbox drops to rolling at a true 3-4 m/s while the rim reads ~1.5 (wheels skid), and a stall
        # hand-back there skipped the "finished braking" check and tipped the base over the nose (Stage 0, combined_v1)
        stall = in_h & (~want_slow) & (self.t_hg >= p[12]) & rolling_gear & (v_rim <= p[10])
        back = in_h & ((cnt >= p[11]) | stall | (p[15] < 0.5))
        self.cool = torch.where(back & stall, p[13].expand_as(self.cool), self.cool)
        mode = torch.where(back, z, mode)
        cnt = torch.where(back, z, cnt)
        self.n_switch = self.n_switch + (go | back).float().sum()
        self.mode = mode
        self.cnt = cnt
        step = 1.0 / torch.clamp(p[14], min=1.0)
        self.w = self.w + torch.clamp(mode - self.w, -step, step)
        w = self.w.unsqueeze(1)

        # --- what each network's native action becomes under this deploy file
        aw_b = dq / 5.0 + self.wgain_b * (a_b - dq / 5.0)
        app_b = self.wmask * aw_b + (1.0 - self.wmask) * (a_b + self.corr_b * dq)
        app_h = self.wmask * torch.clamp(a_h, min=-self.hg_wclip, max=self.hg_wclip) + (1.0 - self.wmask) * a_h
        out = (1.0 - w) * app_b + w * app_h
        # each network's next last-action frame: its own raw output while it fully drives, else the applied action mapped
        # back to its native units (base: inverse of its damping correction; his: the file is his, so applied == native)
        inv_b = self.wmask * (dq / 5.0 + (out - dq / 5.0) / self.wgain_b) + (1.0 - self.wmask) * (out - self.corr_b * dq)
        self.pend_b = torch.where(w < 0.001, a_b, inv_b)
        self.pend_h = torch.where(w > 0.999, a_h, out)
        return out


def build(base_router: str, hg: str, out: str, emu: float = 1.0):
    base = torch.jit.load(base_router, map_location="cpu")
    base.p[14] = 0.0                                          # router ENABLED = 0: our sprint never arms
    hgm = torch.jit.load(hg, map_location="cpu")
    m = Combo(base, hgm, emu=emu).eval()
    s = torch.jit.script(m)
    s.save(out)
    print("wrote", out)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("base_router"); ap.add_argument("hg"); ap.add_argument("out")
    ap.add_argument("--emu", type=float, default=1.0, help="share of the leg damping difference the base shim compensates")
    a = ap.parse_args()
    build(a.base_router, a.hg, a.out, a.emu)
