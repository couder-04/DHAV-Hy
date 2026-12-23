#!/usr/bin/env python3
"""Build V3 composite from base_ring360 low expert + V3 mid/high/stair/vest + V3 router fixes.

Swaps ``roll_net`` in ``Stage2FastPolicy`` with ``base_ring360`` (with a configurable ``wz``
gain when ``|vx| < 0.1`` and ``|vy| < 0.1`` for crisp pure in-place spin), and adds all five
V3_FINAL router protections in clean scalar-float TorchScript:
  1. Bad-terrain mid -> high protection (pitch + lateral ripple, entry < 0.70, trip > 0.95 / 1.60).
  2. Post-rough recovery (0.65 / 45 steps = 0.9 s) + SmoothFast instant-jump removal.
  3. Mid-speed forward -> sudden reverse clamp (clamp cmd_vx >= 0 until vh < 0.4 and w_mid <= 0.01).
  4. High-speed flip bailout (w_high > 0.05 and |gx|>0.37 or |gy|>0.37 or |wy|>5.0 -> mid + 4.5 cap 1.0 s).
  5. Ramp slope lockout (|gx_slope_ema| > 0.14 -> lock out mid/high, force stair, cap |cmd_vx| <= 1.3).
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from typing import List

import torch
import yaml
from torch import Tensor

import build_stage2_composite as S2

V2_DIR = Path(__file__).resolve().parent


class V3LowComboPolicy(S2.Stage2FastPolicy):
    """Stage2FastPolicy with stateful base_ring360 low expert and V3_FINAL scalar-float router."""

    def __init__(
        self,
        roll_net: torch.nn.Module,
        mid_net: torch.nn.Module,
        high_net: torch.nn.Module,
        stair_net: torch.nn.Module,
        vest_net: torch.nn.Module,
        stair_g: Tensor,
        stair_r: Tensor,
        stair_leg: Tensor,
        *,
        low_wz_gain: float = 1.3,
        low_spin_v_thresh: float = 0.1,
        **kwargs,
    ) -> None:
        super().__init__(
            roll_net=roll_net,
            mid_net=mid_net,
            high_net=high_net,
            stair_net=stair_net,
            vest_net=vest_net,
            stair_g=stair_g,
            stair_r=stair_r,
            stair_leg=stair_leg,
            **kwargs,
        )
        self.low_wz_gain: float = float(low_wz_gain)
        self.low_spin_v_thresh: float = float(low_spin_v_thresh)
        self.roll_was_active: bool = False
        self.gr_gx_ema: float = 0.0
        self.bailout_cnt: float = 0.0
        self.gx_slope_ema: float = 0.0
        self.slope_primed: bool = False
        self.register_buffer("x_low", torch.zeros(1, 360, dtype=torch.float32))

    def _reset_v3_extras(self) -> None:
        self.roll_was_active = False
        self.gr_gx_ema = 0.0
        self.bailout_cnt = 0.0
        self.gx_slope_ema = 0.0
        self.slope_primed = False

    @torch.jit.export
    def reset(self) -> None:
        self._reset_local()
        self._reset_v3_extras()
        self.is_reset = True

    def _reset_roll_state(self) -> None:
        self.roll_net._reset(1, self.x_low.device)
        self.roll_net.base._reset(1, self.x_low.device)
        self.roll_net.base.base.phase.zero_()
        self.roll_net.base.base.gate.zero_()
        self.roll_net.base.base.vx_hist.zero_()
        self.roll_net.base.sprint.k.zero_()
        self.roll_net.base.sprint.mirrored.zero_()
        self.roll_net.base.sprint.ext.zero_()
        self.roll_net.base.sprint.inner.inner.phase.zero_()
        self.roll_net.base.sprint.inner.inner.gate.zero_()
        self.roll_net.base.sprint.inner.inner.vx_hist.zero_()

    def _run_roll(self, x: Tensor, p: int) -> Tensor:
        self.x_low.copy_(x)
        if self.roll_was_active:
            self.x_low[0, 246:342].copy_(self.hist4[2, p : p + 6].reshape(-1))
        else:
            # Force full base_ring360 state reset on step 0, auto-reset, or mid->low re-entry.
            self._reset_roll_state()
            self.x_low[0, 326:342].zero_()
        self.roll_was_active = True

        vx_cmd = abs(float(self.x_low[0, 15].item()))
        vy_cmd = abs(float(self.x_low[0, 16].item()))
        if vx_cmd < self.low_spin_v_thresh and vy_cmd < self.low_spin_v_thresh:
            self.x_low[0, 2:18:3].mul_(self.low_wz_gain)
        return self.roll_net(self.x_low).reshape(1, 16)

    def _eval_gsw(
        self,
        x: Tensor,
        vh: float,
        vx: float,
        wx_g2: float,
        wy_g2: float,
        gx_g2: float,
        gy_g2: float,
        force_low: bool = False,
    ) -> Tensor:
        if not self.gsw_primed:
            la = x[0, 246:342].reshape(6, 16)
            self.hist4[2, 0:6].copy_(la)
            self.hist4[2, 6:12].copy_(la)
            self.hist4[3, 0:6].copy_(la)
            self.hist4[3, 6:12].copy_(la)
            self.p_gsw = 0
            self.gsw_primed = True
            self.roll_was_active = False

        if vx >= self.gsw_v_up:
            self.gsw_cnt = self.gsw_cnt + 1.0
        else:
            self.gsw_cnt = 0.0

        if self.gsw_w <= 0.01 or vx >= self.gsw_v_dn:
            self.gsw_b_done = False

        if force_low:
            # Slope lockout: drop mid cleanly and prevent re-entry until off slope.
            self.gsw_cnt = 0.0
            self.gsw_b_done = True
            self.gsw_b_hold = 0.0
            self.gsw_b_quiet = 0.0
            tgt = 0.0
        elif vx < self.gsw_v_dn:
            if self.gsw_w > 0.5 and (not self.gsw_b_done):
                quiet = abs(wx_g2) < 1.2 and abs(wy_g2) < 1.2 and abs(gx_g2) < 0.14 and abs(gy_g2) < 0.14
                self.gsw_b_hold = self.gsw_b_hold + 1.0
                if quiet:
                    self.gsw_b_quiet = self.gsw_b_quiet + 1.0
                else:
                    self.gsw_b_quiet = 0.0
                slow_ok = (self.gsw_vh_dn_max <= 0.0) or (abs(vh) < self.gsw_vh_dn_max)
                done_hold = (
                    slow_ok and (self.gsw_b_hold >= 60.0 or (self.gsw_b_hold >= 17.5 and self.gsw_b_quiet >= 10.0))
                ) or (self.gsw_b_hold >= 200.0)
                if done_hold:
                    self.gsw_b_done = True
                    self.gsw_b_hold = 0.0
                    self.gsw_b_quiet = 0.0
                    tgt = 0.0
                else:
                    tgt = 1.0
            else:
                self.gsw_b_hold = 0.0
                self.gsw_b_quiet = 0.0
                tgt = 0.0
        else:
            self.gsw_b_hold = 0.0
            self.gsw_b_quiet = 0.0
            self.gsw_b_done = False
            if self.gsw_cnt >= 3.0:
                tgt = 1.0
            else:
                tgt = self.gsw_w

        dw = max(-self.gsw_step_w, min(self.gsw_step_w, tgt - self.gsw_w))
        self.gsw_w = max(0.0, min(1.0, self.gsw_w + dw))
        if self.gsw_w <= 0.01:
            self.gsw_b_done = False

        w_f = self.gsw_w
        p = self.p_gsw
        if w_f <= 1e-4:
            out = self._run_roll(x, p)
            self.hist4[2:4, p].copy_(out[0])
            self.hist4[2:4, p + 6].copy_(out[0])
        elif w_f >= 1.0 - 1e-4:
            self.roll_was_active = False
            self.x_tmp.copy_(x)
            if self.mid_vx_cap > 0.0:
                self.x_tmp[0, 0:18:3].clamp_(max=self.mid_vx_cap)
            self.x_tmp[0, 246:342].copy_(self.hist4[3, p : p + 6].reshape(-1))
            out = self.mid_net(self.x_tmp).reshape(1, 16)
            self.hist4[2:4, p].copy_(out[0])
            self.hist4[2:4, p + 6].copy_(out[0])
        else:
            a_r = self._run_roll(x, p)
            self.x_tmp.copy_(x)
            if self.mid_vx_cap > 0.0:
                self.x_tmp[0, 0:18:3].clamp_(max=self.mid_vx_cap)
            self.x_tmp[0, 246:342].copy_(self.hist4[3, p : p + 6].reshape(-1))
            a_m = self.mid_net(self.x_tmp).reshape(1, 16)
            w_eff = (w_f * w_f * (3.0 - 2.0 * w_f)) if self.smoothstep_blend else w_f
            out = a_r * (1.0 - w_eff) + a_m * w_eff
            self.hist4[2, p].copy_(a_r[0])
            self.hist4[2, p + 6].copy_(a_r[0])
            self.hist4[3, p].copy_(a_m[0])
            self.hist4[3, p + 6].copy_(a_m[0])
        self.p_gsw = (p + 1) % 6
        return out

    def forward(self, obs: Tensor) -> Tensor:
        obs_1d = obs.dim() == 1
        x_in = obs.reshape(1, 360)
        curr_t = torch.index_select(x_in[0], 0, self.curr_idx)
        c60 = torch.jit.annotate(List[float], curr_t.tolist())

        la_max = 0.0
        for i in range(16):
            v_la = abs(c60[41 + i])
            if v_la > la_max:
                la_max = v_la
        if la_max < 1e-6:
            self._reset_local()
            self._reset_v3_extras()
            self.sh_g_lp_x = c60[6]
            self.sh_g_lp_y = c60[7]
            self.gx_slope_ema = c60[6]
            self.slope_primed = True
        self.is_reset = False

        vx_raw = c60[0]
        vy_raw = c60[1]
        wz_raw = c60[2]
        wx_raw = c60[3] * 4.0
        wy_raw = c60[4] * 4.0
        wz_g_raw = c60[5] * 4.0
        gx_raw = c60[6]
        gy_raw = c60[7]
        gz_raw = c60[8]

        wv0 = abs(c60[28]) * 20.0
        wv1 = abs(c60[32]) * 20.0
        wv2 = abs(c60[36]) * 20.0
        wv3 = abs(c60[40]) * 20.0
        v_wheel_mean = 0.25 * (wv0 + wv1 + wv2 + wv3) * 0.086
        v_wheel_max = max(max(wv0, wv1), max(wv2, wv3))

        self.x_work.copy_(x_in)

        # 1. DownshiftFast
        rough_now = (self.gr_r_ema > self.gr_r_on) or (self.gr_r_inst > self.gr_r_emerg)
        rough_drop = rough_now and (self.dc_w_prev > 0.5)
        mid_fast_rough = (self.gr_w < 0.5) and rough_now and (self.lp_vh > 5.8) and (vx_raw >= 7.0)
        if vx_raw > 5.5 and self.lp_vh > 5.8 and (rough_drop or mid_fast_rough):
            if not self.dc_active:
                self.dc_cap = max(self.lp_vh, 5.5)
            self.dc_active = True
            self.dc_latch = 75.0
        if self.dc_active:
            if self.gr_r_ema < 0.65:
                self.dc_latch = self.dc_latch - 1.0
            if self.dc_latch > 0.0:
                self.dc_cap = max(5.5, self.dc_cap - 0.06)
            else:
                self.dc_cap = self.dc_cap + 0.06
                if self.dc_cap >= vx_raw:
                    self.dc_active = False
                    self.dc_cap = 99.0
        if self.dc_active:
            self.x_work[0, 0:18:3].clamp_(max=self.dc_cap)
            vx_dc = min(vx_raw, self.dc_cap)
            curr_t[0].fill_(vx_dc)
        else:
            vx_dc = vx_raw

        # 2. Vest velocity estimator
        curr = curr_t.unsqueeze(0)
        if not self.vest_primed:
            self.vest_feat[:, 360:420].copy_(curr)
            self.vest_feat[:, 420:480].copy_(curr)
            self.vest_primed = True
        else:
            self.vest_feat[:, 360:420].mul_(0.9259259259259259).add_(curr, alpha=0.07407407407407407)
            self.vest_feat[:, 420:480].mul_(0.9803921568627451).add_(curr, alpha=0.0196078431372549)
        self.vest_feat[:, :360].copy_(self.x_work)
        vh = float(self.vest_net(self.vest_feat).reshape(-1)[0].item())
        self.lp_vh = vh

        # 3. LaunchFast (heavy payload + steep slope cap + launch pulse)
        if not self.lp_primed:
            for i0 in range(20):
                self.lp_vh_hist[i0] = vh
            self.lp_vh_ptr = 0
            self.lp_primed = True
        self.lp_vh_hist[self.lp_vh_ptr] = vh
        self.lp_vh_ptr = (self.lp_vh_ptr + 1) % 20

        if abs(vx_dc) > 5.5:
            self.lp_fast_cnt = self.lp_fast_cnt + 1.0
        else:
            self.lp_fast_cnt = 0.0
        if (abs(vx_dc) <= 5.5 or self.lp_fast_cnt <= 60.0) and vh < 1.5:
            e_sum = 0.0
            cnt_l = 0
            if abs(c60[27] * 20.0) < 3.0:
                e_sum = e_sum + max(0.0, 0.25 * c60[43] - c60[11])
                cnt_l = cnt_l + 1
            if abs(c60[31] * 20.0) < 3.0:
                e_sum = e_sum + max(0.0, 0.25 * c60[47] - c60[15])
                cnt_l = cnt_l + 1
            if abs(c60[35] * 20.0) < 3.0:
                e_sum = e_sum + max(0.0, 0.25 * c60[51] - c60[19])
                cnt_l = cnt_l + 1
            if abs(c60[39] * 20.0) < 3.0:
                e_sum = e_sum + max(0.0, 0.25 * c60[55] - c60[23])
                cnt_l = cnt_l + 1
            if cnt_l >= 2:
                e_now = e_sum / float(cnt_l)
                if self.lp_n_valid < 0.5:
                    self.lp_e_load = e_now
                else:
                    self.lp_e_load = self.lp_e_load + 0.05405405405405406 * (e_now - self.lp_e_load)
                self.lp_n_valid = self.lp_n_valid + 1.0
                if self.lp_n_valid >= 12.0 and self.lp_e_load > 0.23:
                    self.lp_heavy = True

        c = 6.5 if (self.lp_heavy and vx_dc > 6.5) else vx_dc

        # 4-wheel FK for slope pitch/roll & wheel slip speed
        z0_wh = 0.0
        z1_wh = 0.0
        z2_wh = 0.0
        z3_wh = 0.0
        e0_st = 0.0
        e1_st = 0.0
        e2_st = 0.0
        e3_st = 0.0
        for leg in range(4):
            b = leg * 4
            qh = c60[9 + b] + self.q0_list[b]
            qt = c60[10 + b] + self.q0_list[b + 1]
            qc = c60[11 + b] + self.q0_list[b + 2]
            dt_q = c60[26 + b] * 20.0
            dc_q = c60[27 + b] * 20.0
            dw_q = c60[28 + b] * 20.0
            a2 = qt + qc
            sa1 = math.sin(qt)
            ca1 = math.cos(qt)
            sa2 = math.sin(a2)
            ca2 = math.cos(a2)
            ch = math.cos(qh)
            sh = math.sin(qh)
            sgn_s = 1.0 if (leg == 0 or leg == 2) else -1.0
            hx = 0.2235 if leg < 2 else -0.2235
            hy = 0.0535 if (leg == 0 or leg == 2) else -0.0535
            yl = sgn_s * 0.1442
            xl = -0.25 * sa1 - 0.2209 * sa2
            zl = -0.25 * ca1 - 0.2209 * ca2
            px = hx + xl
            py = hy + ch * yl - sh * zl
            pz = sh * yl + ch * zl
            zv = -(px * gx_raw + py * gy_raw + pz * gz_raw)
            dpx = -0.25 * ca1 * dt_q - 0.2209 * ca2 * (dt_q + dc_q)
            ev = 0.086 * dw_q - dpx
            if leg == 0:
                z0_wh = zv
                e0_st = ev
            elif leg == 1:
                z1_wh = zv
                e1_st = ev
            elif leg == 2:
                z2_wh = zv
                e2_st = ev
            else:
                z3_wh = zv
                e3_st = ev

        d_fr = min(z0_wh, z1_wh) - min(z2_wh, z3_wh)
        d_lr = min(z0_wh, z2_wh) - min(z1_wh, z3_wh)
        sp_now = math.atan(d_fr / 0.447)
        sr_now = math.atan(d_lr / 0.395)
        if not self.lp_sp_primed:
            self.lp_sp_f = sp_now
            self.lp_sr_f = sr_now
            self.lp_sp_primed = True
        else:
            self.lp_sp_f = self.lp_sp_f + 0.04 * (sp_now - self.lp_sp_f)
            self.lp_sr_f = self.lp_sr_f + 0.04 * (sr_now - self.lp_sr_f)

        cap_lp = 1e6
        if -self.lp_sp_f > 0.08726646259971647:
            fg = min(1.0, (-self.lp_sp_f - 0.08726646259971647) / 0.0698131700797732)
            cap_lp = min(cap_lp, 5.0 - fg)
        if self.lp_sp_f > 0.15707963267948966:
            fg0 = min(1.0, (self.lp_sp_f - 0.15707963267948966) / 0.10471975511965974)
            cap_lp = min(cap_lp, 6.0 - 3.0 * fg0)
        asr = abs(self.lp_sr_f)
        if asr > 0.06981317007977318:
            fg1 = min(1.0, (asr - 0.06981317007977318) / 0.06981317007977318)
            cap_lp = min(cap_lp, 6.0 - 3.0 * fg1)
        steep_lp = (cap_lp < 1e5) or (self.slope_primed and abs(self.gx_slope_ema) > 0.14)
        c0 = cap_lp if (cap_lp < 1e5 and c > cap_lp) else c

        if abs(c0) > 0.3:
            self.lp_run_t = self.lp_run_t + 1.0
        else:
            self.lp_run_t = 0.0
        straight = (abs(vy_raw) < 0.15) and (abs(wz_raw) < 0.15)
        self.lp_steady = (self.lp_steady + 1.0) if (abs(c0 - self.lp_c_prev) < 0.01) else 0.0
        self.lp_c_prev = c0
        stable_lp = self.lp_steady >= 10.0
        self.lp_rearm = (self.lp_rearm + 1.0) if (c0 < 3.6 or vh < 3.3) else 0.0

        cb = 8.6 if c0 >= 7.0 else 6.2
        if (
            c0 >= 3.6
            and c0 < cb
            and (not self.lp_heavy)
            and (not steep_lp)
            and stable_lp
            and straight
            and vh < 3.3
            and self.lp_t > 80.0
            and self.lp_rearm >= 25.0
        ):
            self.lp_t = 0.0
            self.lp_rearm = 0.0

        tilt0 = math.sqrt(gx_raw * gx_raw + gy_raw * gy_raw)
        if not self.lp_tilt_n:
            self.lp_tilt_f = tilt0
            self.lp_tilt_n = True
        else:
            self.lp_tilt_f = self.lp_tilt_f + 0.038461538 * (tilt0 - self.lp_tilt_f)
        if (
            (not (self.slope_primed and abs(self.gx_slope_ema) > 0.14))
            and c0 >= 3.6
            and straight
            and tilt0 < 0.32
            and self.lp_tilt_f < 0.32
        ):
            self.sr_st_mode = False

        if self.lp_t < 80.0:
            if (not straight) or c0 < 3.6 or tilt0 > 0.15 or self.lp_heavy or steep_lp:
                self.lp_t = 1e9
                ce = c0
            else:
                if self.lp_t < 50.0:
                    ce = max(c0, cb)
                else:
                    ce = max(c0, cb + (c0 - cb) * ((self.lp_t - 50.0) / 30.0))
                self.lp_t = self.lp_t + 1.0
        else:
            ce = c0

        # 4. StairRouterFast pre-step (speed & stair heading hold)
        wz_u = 0.0 if abs(wz_raw) < 0.05 else wz_raw
        z_arr = [z0_wh, z1_wh, z2_wh, z3_wh]
        e_arr = [e0_st, e1_st, e2_st, e3_st]
        if z_arr[1] < z_arr[0]:
            i0, i1 = 1, 0
        else:
            i0, i1 = 0, 1
        if z_arr[2] < z_arr[i0]:
            i0, i1 = 2, i0
        elif z_arr[2] < z_arr[i1]:
            i1 = 2
        if z_arr[3] < z_arr[i0]:
            i0, i1 = 3, i0
        elif z_arr[3] < z_arr[i1]:
            i1 = 3
        v_med = 0.5 * (e_arr[i0] + e_arr[i1])
        if not self.sr_primed:
            self.sr_v_f = v_med
            self.sr_primed = True
        else:
            self.sr_v_f = 0.97 * vh + 0.03 * v_med
        sr_v_f = self.sr_v_f

        if abs(ce) > 0.15 or abs(vy_raw) > 0.1:
            self.sr_move_t = 150.0
        elif self.sr_move_t > 0.0:
            self.sr_move_t = self.sr_move_t - 1.0
        if self.sr_move_t > 0.0 and (abs(ce) >= 0.15 or wz_u == 0.0):
            denom_sr = max(0.25, gy_raw * gy_raw + gz_raw * gz_raw)
            rate_sr = -(wy_raw * gy_raw + wz_g_raw * gz_raw) / denom_sr
            self.sr_psi = max(-0.3, min(0.3, self.sr_psi + (rate_sr - wz_u) * 0.02))
            if (abs(ce) < 0.5 and abs(vy_raw) < 0.1) or wz_u != 0.0:
                self.sr_psi_i = 0.0
            else:
                self.sr_psi_i = max(-0.5, min(0.5, self.sr_psi_i + self.sr_psi * 0.02))
            lim_sr = 0.5 if abs(ce) >= 0.5 else max(0.12, abs(wz_u))
            wz_eff = max(-lim_sr, min(lim_sr, wz_u - 3.0 * self.sr_psi - self.sr_psi_i))
        else:
            self.sr_psi = 0.0
            self.sr_psi_i = 0.0
            wz_eff = wz_u
        wz_lim = min(0.5, max(0.15, 1.2 / max(sr_v_f, 1.0)))
        wz_eff = max(-wz_lim, min(wz_lim, wz_eff))

        slope_prev = self.slope_primed and (abs(self.gx_slope_ema) > 0.14)
        in_st = (self.sr_w_st > 0.0) or self.sr_st_mode or slope_prev
        if in_st or self.sr_w_st > 0.05:
            self.x_tmp2.copy_(self.x_work)
            self.x_tmp2[0, 15].fill_(max(-1.3, min(1.3, ce)) if slope_prev else ce)

        p_sr = self.p_sr
        has_base_for = float(self.base_for[p_sr : p_sr + 6].max().item()) > 0.5
        if in_st:
            vx_base = max(-1.3, min(1.3, ce)) if slope_prev else max(-0.6, min(1.2, ce))
            vy_base = max(-0.3, min(0.3, vy_raw))
            wz_base = max(-0.8, min(0.8, wz_eff))
        else:
            vx_base = ce
            vy_base = vy_raw
            wz_base = wz_raw

        if has_base_for:
            la_b = self.x_work[0, 246:342].reshape(6, 16)
            mb = (self.base_for[p_sr : p_sr + 6] > 0.5).unsqueeze(1)
            la_b.copy_(torch.where(mb, self.base_last[p_sr : p_sr + 6], la_b))

        # 5. PayloadFast
        if max(abs(vx_base), max(abs(vy_base), abs(wz_base))) < 0.05 and v_wheel_max < 1.0:
            self.pc_still = self.pc_still + 1.0
        else:
            self.pc_still = 0.0
        if self.pc_still >= 50.0:
            e_now_pc = (
                (0.25 * c60[43] - c60[11])
                + (0.25 * c60[47] - c60[15])
                + (0.25 * c60[51] - c60[19])
                + (0.25 * c60[55] - c60[23])
            ) * 0.25
            self.pc_e = self.pc_e + 0.047619047619047616 * (e_now_pc - self.pc_e)
            if self.pc_still >= 75.0:
                self.pc_heavy = self.pc_e > 0.21
        if self.pc_heavy and vx_base > 7.0:
            vx_base = 7.0

        # 6. YawFast (standstill gyro/tilt calibration + heading hold)
        if not self.yk_primed:
            self.yk_primed = True
        if (
            max(abs(vx_base), max(abs(vy_base), abs(wz_base))) < 0.02
            and max(abs(wx_raw), max(abs(wy_raw), abs(wz_g_raw))) < 0.3
        ):
            dq_m = 0.0
            for leg0 in range(4):
                b0 = 25 + leg0 * 4
                dq_m = dq_m + abs(c60[b0]) + abs(c60[b0 + 1]) + abs(c60[b0 + 2])
            still_yk = (dq_m * 20.0 / 12.0) < 0.35
        else:
            still_yk = False

        if still_yk:
            self.yk_still_steps = self.yk_still_steps + 1.0
            if self.yk_still_steps <= 100.0:
                if self.yk_still_steps > 50.0:
                    self.yk_bias_sum[0] = self.yk_bias_sum[0] + wx_raw
                    self.yk_bias_sum[1] = self.yk_bias_sum[1] + wy_raw
                    self.yk_bias_sum[2] = self.yk_bias_sum[2] + wz_g_raw
                    self.yk_grav_sum[0] = self.yk_grav_sum[0] + gx_raw
                    self.yk_grav_sum[1] = self.yk_grav_sum[1] + gy_raw
                    self.yk_grav_sum[2] = self.yk_grav_sum[2] + gz_raw
                if self.yk_still_steps >= 100.0:
                    if not self.yk_bias_primed:
                        self.yk_gyro_bias[0] = self.yk_bias_sum[0] / 50.0
                        self.yk_gyro_bias[1] = self.yk_bias_sum[1] / 50.0
                        self.yk_gyro_bias[2] = self.yk_bias_sum[2] / 50.0
                        self.yk_bias_primed = True
                    if not self.yk_tilt_primed:
                        gm0 = self.yk_grav_sum[0] / 50.0
                        gm1 = self.yk_grav_sum[1] / 50.0
                        gm2 = self.yk_grav_sum[2] / 50.0
                        gn_ = math.sqrt(gm0 * gm0 + gm1 * gm1 + gm2 * gm2)
                        if gn_ > 1e-6:
                            gux = gm0 / gn_
                            guy = gm1 / gn_
                            guz = gm2 / gn_
                            if math.sqrt(gux * gux + guy * guy) < 0.08:
                                r_ang = max(
                                    -0.08726646259971647,
                                    min(0.08726646259971647, math.atan2(guy, math.sqrt(gux * gux + guz * guz))),
                                )
                                p_ang = max(-0.08726646259971647, min(0.08726646259971647, math.atan2(-gux, -guz)))
                                cr = math.cos(-r_ang)
                                sr = math.sin(-r_ang)
                                cp = math.cos(-p_ang)
                                sp_r = math.sin(-p_ang)
                                self.yk_r00 = cp
                                self.yk_r01 = 0.0
                                self.yk_r02 = sp_r
                                self.yk_r10 = sr * sp_r
                                self.yk_r11 = cr
                                self.yk_r12 = -sr * cp
                                self.yk_r20 = -cr * sp_r
                                self.yk_r21 = sr
                                self.yk_r22 = cr * cp
                                self.yk_R_cal[0, 0].fill_(self.yk_r00)
                                self.yk_R_cal[0, 1].fill_(self.yk_r01)
                                self.yk_R_cal[0, 2].fill_(self.yk_r02)
                                self.yk_R_cal[1, 0].fill_(self.yk_r10)
                                self.yk_R_cal[1, 1].fill_(self.yk_r11)
                                self.yk_R_cal[1, 2].fill_(self.yk_r12)
                                self.yk_R_cal[2, 0].fill_(self.yk_r20)
                                self.yk_R_cal[2, 1].fill_(self.yk_r21)
                                self.yk_R_cal[2, 2].fill_(self.yk_r22)
                        self.yk_tilt_primed = True
        else:
            self.yk_still_steps = 0.0
            for i in range(3):
                self.yk_bias_sum[i] = 0.0
                self.yk_grav_sum[i] = 0.0

        if self.yk_bias_primed or self.yk_tilt_primed:
            g6 = self.x_work[0, 18:36].reshape(6, 3) * 4.0
            if self.yk_bias_primed:
                g6[:, 0].sub_(self.yk_gyro_bias[0])
                g6[:, 1].sub_(self.yk_gyro_bias[1])
                g6[:, 2].sub_(self.yk_gyro_bias[2])
            if self.yk_tilt_primed:
                g6 = torch.matmul(g6, self.yk_R_cal.t())
            self.x_work[0, 18:36].copy_((g6 * 0.25).reshape(-1))
        if self.yk_tilt_primed:
            p6 = torch.matmul(self.x_work[0, 36:54].reshape(6, 3), self.yk_R_cal.t())
            self.x_work[0, 36:54].copy_(p6.reshape(-1))

        self.yk_v_ref = self.yk_v_ref + max(-0.06, min(0.1, vx_base - self.yk_v_ref))
        quiet_yk = abs(wz_base) < 0.08
        on_h = quiet_yk and (self.yk_v_ref > 0.5 or abs(vy_base) > 0.15)
        if on_h or (quiet_yk and self.yk_bias_primed):
            w0_c = wx_raw - self.yk_gyro_bias[0]
            w1_c = wy_raw - self.yk_gyro_bias[1]
            w2_c = wz_g_raw - self.yk_gyro_bias[2]
            if self.yk_tilt_primed:
                wy_c = self.yk_r10 * w0_c + self.yk_r11 * w1_c + self.yk_r12 * w2_c
                wz_c = self.yk_r20 * w0_c + self.yk_r21 * w1_c + self.yk_r22 * w2_c
                gy_c = self.yk_r10 * gx_raw + self.yk_r11 * gy_raw + self.yk_r12 * gz_raw
                gz_c = self.yk_r20 * gx_raw + self.yk_r21 * gy_raw + self.yk_r22 * gz_raw
            else:
                wy_c, gy_c, wz_c, gz_c = w1_c, gy_raw, w2_c, gz_raw
            rate_yk = -(wy_c * gy_c + wz_c * gz_c) / max(0.25, gy_c * gy_c + gz_c * gz_c)
            lk = 0.9 if (abs(vx_base) < 0.5 and self.yk_v_ref > 0.5) else 1.0
            self.yk_psi = max(-0.35, min(0.35, self.yk_psi * lk + rate_yk * 0.02))
        else:
            self.yk_psi = 0.0
            self.yk_psi_i = 0.0

        if on_h:
            if abs(vx_base) < 0.5 and self.yk_v_ref > 0.5:
                self.yk_psi_i = 0.0
            else:
                self.yk_psi_i = max(-1.0, min(1.0, self.yk_psi_i + self.yk_psi * 0.02))
            eff_max = 0.14 if min(abs(vx_base), self.yk_v_ref) < 2.6 else 2.0
            wz_hold = max(-eff_max, min(eff_max, -(5.0 * self.yk_psi + 2.0 * self.yk_psi_i)))
            self.yk_wz_prev = wz_hold
            wz_base1 = wz_hold
        else:
            self.yk_psi_i = 0.0
            self.yk_wz_prev = 0.0
            wz_base1 = wz_base

        if self.yk_bias_primed or self.yk_tilt_primed:
            gx_g2 = float(self.x_work[0, 51].item())
            gy_g2 = float(self.x_work[0, 52].item())
            wx_g2 = float(self.x_work[0, 33].item()) * 4.0
            wy_g2 = float(self.x_work[0, 34].item()) * 4.0
        else:
            gx_g2, gy_g2, wx_g2, wy_g2 = gx_raw, gy_raw, wx_raw, wy_raw

        # Fix 5: Slow pitch EMA (tau ~ 0.4 s) -> slope lockout + stair force + 1.3 m/s cap
        if not self.slope_primed:
            self.gx_slope_ema = gx_g2
            self.slope_primed = True
        else:
            self.gx_slope_ema = self.gx_slope_ema + 0.047619047619047616 * (gx_g2 - self.gx_slope_ema)
        on_slope = abs(self.gx_slope_ema) > 0.14
        if on_slope:
            vx_base = max(-1.3, min(1.3, vx_base))

        # Fix 4: Hard-preset high-speed flip bailout (1.0 s = 50 steps)
        bail_trig = (self.gr_w > 0.05) and (abs(gx_g2) > 0.37 or abs(gy_g2) > 0.37 or abs(wy_g2) > 5.0)
        if bail_trig:
            self.bailout_cnt = 50.0
        elif self.bailout_cnt > 0.0:
            self.bailout_cnt = self.bailout_cnt - 1.0
        bail_active = self.bailout_cnt > 0.0
        if bail_active and vx_base > 4.5:
            vx_base = 4.5

        # Fix 3: Mid-speed forward -> sudden reverse clamp (brake cleanly to full stop first)
        rev_blocked = (vh >= 0.4) or (self.gsw_w > 0.01)
        if rev_blocked and vx_base < 0.0:
            vx_base = 0.0

        # 7. GuardFast
        if not self.g2_primed:
            self.g2_prev = vx_base
            self.g2_gslew = vx_base
            self.g2_v_cap = 11.0
            self.g2_primed = True
        if vx_base < 0.3:
            self.g2_idle_cnt = self.g2_idle_cnt + 1.0
            if self.g2_idle_cnt > 50.0:
                self.g2_r = 0.0
                self.g2_lock = False
                self.g2_lock_t = 0.0
        else:
            self.g2_idle_cnt = 0.0
        self.g2_launch_cnt = 0.0 if vx_base < 1.0 else (self.g2_launch_cnt + 1.0)
        e_g2 = max(abs(gy_g2) / 0.21, max(abs(wx_g2) / 4.4, abs(wy_g2) / 2.6))
        if self.g2_launch_cnt > 125.0:
            e_g2 = max(e_g2, abs(gx_g2) / 0.2)
        elif e_g2 < 1.6:
            e_g2 = 0.0
        if vx_base < 7.5 or vx_base < self.g2_gslew - 0.5:
            e_g2 = 0.0
        self.g2_r = max(e_g2, self.g2_r * 0.9801986813545227)
        if self.g2_r > 99.0:
            self.g2_lock = True
            self.g2_lock_t = 0.0
        elif self.g2_lock:
            self.g2_lock_t = self.g2_lock_t + 1.0
            if self.g2_r < 0.7 and self.g2_lock_t > 1500.0:
                self.g2_lock = False
        vc_g2 = 11.0 - 6.5 * min(1.0, max(0.0, (self.g2_r - 1.05) / 0.45))
        if self.g2_lock:
            vc_g2 = min(vc_g2, 5.5)
        if vc_g2 >= self.g2_v_cap:
            self.g2_v_cap = min(vc_g2, self.g2_v_cap + 0.5)
        else:
            self.g2_v_cap = max(vc_g2, self.g2_v_cap - 0.12)

        if vx_base >= self.g2_gslew:
            self.g2_hold_cnt = 0.0
            gs = vx_base
        else:
            gs0 = self.g2_prev if self.g2_gslew > self.g2_prev + 0.2 else self.g2_gslew
            nxt = max(vx_base, gs0 - 0.12)
            if gs0 >= 7.6 and nxt < 7.6 and self.g2_hold_cnt < 100.0 and abs(wy_g2) > 0.7:
                self.g2_hold_cnt = self.g2_hold_cnt + 1.0
                gs = 7.6
            else:
                gs = nxt
        self.g2_gslew = gs
        g_out = min(gs, self.g2_v_cap) if vx_base >= 7.5 else gs
        if vx_base >= gs:
            g_out = min(g_out, vx_base)
        if bail_active:
            g_out = min(g_out, 4.5)
            self.g2_gslew = min(self.g2_gslew, 4.5)
        if on_slope:
            g_out = max(-1.3, min(1.3, g_out))
            self.g2_gslew = max(-1.3, min(1.3, self.g2_gslew))
        if rev_blocked and g_out < 0.0:
            g_out = 0.0
        self.g2_prev = g_out

        # 8. SmoothFast (Fix 2: smooth +0.12/step ramp always, NO g_out >= 8.0 instant-jump bypass)
        self.sd_vs = self.sd_vs + max(-0.5, min(0.12, g_out - self.sd_vs))
        if bail_active and self.sd_vs > 4.5:
            self.sd_vs = 4.5
        if rev_blocked and self.sd_vs < 0.0:
            self.sd_vs = 0.0
        p_sd_cmd = self.p_sd_cmd
        self.sd_cmd[p_sd_cmd, 0].fill_(self.sd_vs)
        self.sd_cmd[p_sd_cmd, 1].fill_(vy_base)
        self.sd_cmd[p_sd_cmd, 2].fill_(wz_base1)
        self.sd_cmd[p_sd_cmd + 6, 0].fill_(self.sd_vs)
        self.sd_cmd[p_sd_cmd + 6, 1].fill_(vy_base)
        self.sd_cmd[p_sd_cmd + 6, 2].fill_(wz_base1)
        self.p_sd_cmd = (p_sd_cmd + 1) % 6
        p_sc0 = self.p_sd_cmd
        self.x_work[0, 0:18].copy_(self.sd_cmd[p_sc0 : p_sc0 + 6].reshape(-1))
        if self.sd_primed and self.sd_w > 0.0:
            p_so0 = self.p_sd_own
            self.x_work[0, 246:342].reshape(6, 16)[:, 3::4].copy_(self.sd_own[p_so0 : p_so0 + 6, 3::4])

        # 9. RoughFast (Fix 1: lateral + pitch ripple; Fix 2: 0.65 / 45-step post-rough recovery)
        sd_vs = self.sd_vs
        if not self.gr_primed:
            la_gr = self.x_work[0, 246:342].reshape(6, 16)
            self.hist4[0, 0:6].copy_(la_gr)
            self.hist4[0, 6:12].copy_(la_gr)
            self.hist4[1, 0:6].copy_(la_gr)
            self.hist4[1, 6:12].copy_(la_gr)
            self.p_gr = 0
            self.gr_gx_ema = gx_g2
            self.gr_gy_ema = gy_g2
            self.gr_primed = True
        else:
            self.gr_gx_ema = self.gr_gx_ema + 0.038461538461538464 * (gx_g2 - self.gr_gx_ema)
            self.gr_gy_ema = self.gr_gy_ema + 0.038461538461538464 * (gy_g2 - self.gr_gy_ema)
        dgx_gr = gx_g2 - self.gr_gx_ema
        dgy_gr = gy_g2 - self.gr_gy_ema
        r_lat_gr = max(abs(dgy_gr) / 0.18, abs(wx_g2) / 4.0)
        r_pitch_gr = max(abs(dgx_gr) / 0.15, abs(wy_g2) / 4.0)
        r_inst_gr = max(r_lat_gr, r_pitch_gr)
        r_ema_gr = self.gr_r_ema + 0.07407407407407407 * (r_inst_gr - self.gr_r_ema)
        self.gr_r_ema = r_ema_gr
        self.gr_r_inst = r_inst_gr

        vh_a = abs(vh)
        if sd_vs < 0.5 and vh_a < 0.5:
            self.gr_stop_cnt = self.gr_stop_cnt + 1.0
            if self.gr_stop_cnt >= 50.0:
                self.gr_rough_latched = False
        else:
            self.gr_stop_cnt = 0.0

        self.gr_cnt = (self.gr_cnt + 1.0) if (sd_vs >= self.gr_v_up) else 0.0
        r_off_eff = 0.65 if self.gr_rough_latched else 0.70
        self.gr_smooth_cnt = (self.gr_smooth_cnt + 1.0) if (r_ema_gr < r_off_eff) else 0.0
        if self.gr_dwell_cnt > 0.0:
            self.gr_dwell_cnt = self.gr_dwell_cnt - 1.0

        emerg_gr = (r_inst_gr > self.gr_r_emerg) or (sd_vs < 1.0) or bail_active or on_slope
        rough_trip = (r_ema_gr > self.gr_r_on) or (r_inst_gr > self.gr_r_emerg)
        dwell_ok = (self.gr_dwell_cnt <= 0.0) or emerg_gr
        vh_req = self.gr_vh_up_rough if self.gr_rough_latched else self.gr_vh_up_min
        vh_ok = vh_a >= vh_req
        n_sm_req = 45.0 if self.gr_rough_latched else 20.0

        if self.gr_gear_tgt:
            if (sd_vs < self.gr_v_dn and dwell_ok) or rough_trip or bail_active or on_slope:
                self.gr_gear_tgt = False
                self.gr_dwell_cnt = 25.0
                if rough_trip or bail_active:
                    self.gr_rough_latched = True
                    self.gr_smooth_cnt = 0.0
        else:
            if rough_trip:
                self.gr_rough_latched = True
                self.gr_smooth_cnt = 0.0
            if (
                (not bail_active)
                and (not on_slope)
                and dwell_ok
                and self.gsw_w >= 0.99
                and vh_ok
                and self.gr_cnt >= 3.0
                and (r_ema_gr < 0.70)
                and self.gr_smooth_cnt >= n_sm_req
            ):
                self.gr_gear_tgt = True
                self.gr_dwell_cnt = 25.0
                self.gr_rough_latched = False

        tgt_gr = 1.0 if self.gr_gear_tgt else 0.0
        dgr = max(-self.gr_step_w, min(self.gr_step_w, tgt_gr - self.gr_w))
        self.gr_w = max(0.0, min(1.0, self.gr_w + dgr))

        gr_w = self.gr_w
        p_gr = self.p_gr
        if gr_w <= 1e-4:
            self.x_work[0, 246:342].copy_(self.hist4[0, p_gr : p_gr + 6].reshape(-1))
            a_sub = self._eval_gsw(self.x_work, vh, sd_vs, wx_g2, wy_g2, gx_g2, gy_g2, force_low=on_slope)
            self.hist4[0:2, p_gr].copy_(a_sub[0])
            self.hist4[0:2, p_gr + 6].copy_(a_sub[0])
        elif gr_w >= 1.0 - 1e-4:
            self.x_work[0, 246:342].copy_(self.hist4[1, p_gr : p_gr + 6].reshape(-1))
            a_sub = self._run_high(self.x_work).reshape(1, 16)
            self.hist4[0:2, p_gr].copy_(a_sub[0])
            self.hist4[0:2, p_gr + 6].copy_(a_sub[0])
        else:
            self.x_work[0, 246:342].copy_(self.hist4[0, p_gr : p_gr + 6].reshape(-1))
            a_low = self._eval_gsw(self.x_work, vh, sd_vs, wx_g2, wy_g2, gx_g2, gy_g2, force_low=on_slope)
            self.x_work[0, 246:342].copy_(self.hist4[1, p_gr : p_gr + 6].reshape(-1))
            a_high = self._run_high(self.x_work).reshape(1, 16)
            w_gr_eff = (gr_w * gr_w * (3.0 - 2.0 * gr_w)) if self.smoothstep_blend else gr_w
            a_sub = a_low * (1.0 - w_gr_eff) + a_high * w_gr_eff
            self.hist4[0, p_gr].copy_(a_low[0])
            self.hist4[0, p_gr + 6].copy_(a_low[0])
            self.hist4[1, p_gr].copy_(a_high[0])
            self.hist4[1, p_gr + 6].copy_(a_high[0])
        self.p_gr = (p_gr + 1) % 6

        p_so = self.p_sd_own
        self.sd_own[p_so].copy_(a_sub[0])
        self.sd_own[p_so + 6].copy_(a_sub[0])
        self.p_sd_own = (p_so + 1) % 6
        self.sd_primed = True

        on_sd = max(abs(g_out), max(abs(vy_base), abs(wz_base1))) < 0.05
        self.sd_cnt = (self.sd_cnt + 1.0) if on_sd else 0.0
        sd_active = (self.sd_cnt >= 20.0) and (v_wheel_mean < 0.3)
        tgt_sd = 1.0 if sd_active else 0.0
        step_sd = 0.05 if sd_active else 0.2
        self.sd_w = max(0.0, min(1.0, self.sd_w + max(-step_sd, min(step_sd, tgt_sd - self.sd_w))))

        self.act_out.copy_(a_sub)
        if self.sd_w > 0.0:
            self.act_out[0, 3::4].mul_(1.0 - self.sd_w)

        # 10. PitchFast
        if v_wheel_mean < 6.0:
            p_pff = math.asin(max(-1.0, min(1.0, gx_raw)))
            if p_pff > 0.05:
                e_pff = p_pff - 0.05
            elif p_pff < -0.05:
                e_pff = p_pff + 0.05
            else:
                e_pff = 0.0
            off_pff = max(-0.6, min(0.6, 8.0 * e_pff))
            if off_pff != 0.0:
                a0_p = self.act_out[0]
                a0_p[1].sub_(off_pff)
                a0_p[5].sub_(off_pff)
                a0_p[2].add_(off_pff)
                a0_p[6].add_(off_pff)
                a0_p[9].add_(off_pff)
                a0_p[13].add_(off_pff)
                a0_p[10].sub_(off_pff)
                a0_p[14].sub_(off_pff)

        # 11. StairRouterFast post-step (Fix 5: override |v_est|<2.2 on slopes, force stair)
        self.base_last[p_sr].copy_(self.act_out[0])
        self.base_last[p_sr + 6].copy_(self.act_out[0])
        tilt_cos = (-gz_raw) / max(1e-6, math.sqrt(gx_raw * gx_raw + gy_raw * gy_raw + gz_raw * gz_raw))
        strafe = (abs(ce) < 0.8 and abs(vy_raw) > 0.15) or (abs(ce) < 0.15 and abs(wz_u) > 0.15)
        base_on = (self.sr_w_st < 0.05) and (not strafe)
        can_stair = on_slope or ((ce < 3.5) and (abs(sr_v_f) < self.st_v_max))

        self.sr_c_up = (self.sr_c_up + 1.0) if (can_stair and abs(d_fr) > 0.07 and ce > 0.3) else 0.0
        self.sr_blk = (self.sr_blk + 1.0) if (base_on and can_stair and ce > 0.3 and sr_v_f < 0.25) else 0.0
        self.sr_head_bad = (
            (self.sr_head_bad + 1.0)
            if (
                base_on
                and can_stair
                and ce > 0.3
                and abs(self.sr_psi) >= 0.29
                and abs(wz_u) >= 0.3
                and tilt_cos > 0.985
            )
            else 0.0
        )
        self.sr_c_flat = (
            (self.sr_c_flat + 1.0) if (abs(d_fr) < 0.03 and abs(d_lr) < 0.03 and tilt_cos > 0.9945) else 0.0
        )

        if not self.sr_st_mode:
            self.sr_since_exit = self.sr_since_exit + 1.0
            need = 5.0 if self.sr_since_exit < 150.0 else 10.0
            if (self.sr_c_up >= need) or (self.sr_blk >= 60.0) or (self.sr_head_bad >= 50.0):
                self.sr_st_mode = True
                self.sr_c_flat = 0.0
                self.sr_st_t = 0.0
                self.sr_blk = 0.0
                self.sr_head_bad = 0.0
        else:
            self.sr_st_t = self.sr_st_t + 1.0
            if (not on_slope) and self.sr_c_flat >= 100.0 and self.sr_st_t >= 75.0:
                self.sr_st_mode = False
                self.sr_since_exit = 0.0
                self.sr_c_up = 0.0

        self.sr_vx_steady = (self.sr_vx_steady + 1.0) if (abs(ce - self.sr_vx_prev) < 0.02) else 0.0
        self.sr_vx_prev = ce
        steady_walk_ok = (ce < -0.15) or (abs(gx_raw) >= 0.15) or (self.sr_vx_steady >= 12.0) or (self.sr_w_st > 0.05)
        low_speed_walk = abs(ce) >= 0.15 and abs(ce) <= 1.5 and abs(vy_raw) <= 0.15 and (not strafe) and steady_walk_ok
        if self.sr_w_st < 0.05 and low_speed_walk:
            low_speed_walk = abs(sr_v_f) < 2.0

        self.sr_since_fast = 0.0 if abs(ce) > 3.5 else (self.sr_since_fast + 1.0)
        self.sr_walk_t = (self.sr_walk_t + 1.0) if abs(ce) <= 1.5 else 0.0
        s8_tgt = 1.0 if (on_slope or self.sr_st_mode or low_speed_walk) else 0.0
        self.sr_w_st = max(0.0, min(1.0, self.sr_w_st + max(-0.2, min(0.2, s8_tgt - self.sr_w_st))))

        if s8_tgt > 0.5 or self.sr_w_st > 0.0:
            if on_slope:
                sx = max(-1.3, min(1.3, ce))
            else:
                vx_hi_s = 1.2 if self.sr_st_mode else 1.5
                sx = max(-0.6, min(vx_hi_s, ce))
            if rev_blocked and sx < 0.0:
                sx = 0.0
            sy = max(-0.3, min(0.3, vy_raw))
            sz = max(-0.8, min(0.8, wz_eff))
            obs_sr = self.x_tmp2 if (in_st or self.sr_w_st > 0.05) else self.x_work
            a_stair = self._run_stair(obs_sr, sx, sy, sz)
            self.act_out.mul_(1.0 - self.sr_w_st).add_(a_stair, alpha=self.sr_w_st)

        f_sr = 1.0 if self.sr_w_st > 0.05 else 0.0
        self.base_for[p_sr].fill_(f_sr)
        self.base_for[p_sr + 6].fill_(f_sr)
        self.p_sr = (p_sr + 1) % 6

        # 12. HoldFast (slope hold PI brake + steep crouch)
        self.sh_g_lp_x = self.sh_g_lp_x + 0.09090909090909091 * (gx_raw - self.sh_g_lp_x)
        self.sh_g_lp_y = self.sh_g_lp_y + 0.09090909090909091 * (gy_raw - self.sh_g_lp_y)
        cmd_small = max(abs(vx_raw), max(abs(vy_raw), abs(wz_raw))) < 0.05
        if cmd_small:
            self.sh_idle = self.sh_idle + 1.0
        else:
            self.sh_idle = 0.0
            self.sh_aborted = False
        heavy_sh = self.lp_heavy and (self.lp_e_load > 0.26)
        uphill_g = -self.sh_g_lp_x
        heavy_up_suppress = heavy_sh and (uphill_g > 0.06)
        tilted_sh = math.sqrt(self.sh_g_lp_x * self.sh_g_lp_x + self.sh_g_lp_y * self.sh_g_lp_y) > 0.06
        engage_sh = cmd_small and tilted_sh and (self.sh_idle >= 10.0) and (not self.sh_aborted)

        if not engage_sh:
            if self.sh_on:
                self.sh_drift.zero_()
                self.sh_integ.zero_()
                self.sh_on = False
                self.sh_hi_t = 0.0
                self.sh_is_steep = False
        else:
            proceed_sh = True
            if not self.sh_on:
                creeping_back = vh < -0.1
                creeping_dn = (self.sh_g_lp_x > 0.0) and (vh > 0.1) and (vh < 0.8) and (v_wheel_mean < 0.8)
                will_steep = uphill_g > 0.3
                if (not (creeping_back or creeping_dn)) or ((not will_steep) and heavy_up_suppress):
                    proceed_sh = False
                else:
                    self.sh_drift.zero_()
                    self.sh_integ.zero_()
                    self.sh_hi_t = 0.0
                    self.sh_on = True
                    self.sh_is_steep = will_steep
                    self.sh_leg_cur.copy_(torch.index_select(self.act_out[0], 0, self.leg_idx))
            if proceed_sh:
                if (not self.sh_is_steep) and heavy_up_suppress:
                    self.sh_drift.zero_()
                    self.sh_integ.zero_()
                    self.sh_on = False
                    self.sh_hi_t = 0.0
                    self.sh_is_steep = False
                elif (not self.sh_is_steep) and (abs(self.sh_g_lp_x) > 0.34):
                    self.sh_drift.zero_()
                    self.sh_integ.zero_()
                    self.sh_on = False
                    self.sh_hi_t = 0.0
                    self.sh_is_steep = False
                    self.sh_aborted = True
                else:
                    dq_w = torch.index_select(x_in[0, 230:246], 0, self.w_idx) * 20.0
                    self.sh_drift.add_(dq_w, alpha=0.02)
                    self.sh_integ.add_(self.sh_drift, alpha=0.02)
                    a_w = torch.clamp((-3.0 * self.sh_drift - 0.3 * self.sh_integ) / 5.0, -2.0, 2.0)
                    if not self.sh_is_steep:
                        self.act_out[0].index_copy_(0, self.w_idx, a_w)
                    else:
                        self.sh_hi_t = self.sh_hi_t + 1.0
                        if self.sh_hi_t < 100.0:
                            self.sh_drift.zero_()
                            self.sh_integ.zero_()
                        else:
                            self.act_out[0].index_copy_(0, self.w_idx, a_w)
                        self.sh_leg_cur.add_((self.hold_leg_tgt - self.sh_leg_cur) * 0.1)
                        self.act_out[0].index_copy_(0, self.leg_idx, self.sh_leg_cur)

        self.dc_w_prev = self.gr_w

        # 13. Sagittal ipsilateral self-collision barrier
        if self.sc_barrier:
            a0 = self.act_out[0]
            al = torch.jit.annotate(List[float], a0.tolist())
            if al[2] < -5.28:
                a0[2].fill_(-5.28)
                al[2] = -5.28
            if al[6] < -5.28:
                a0[6].fill_(-5.28)
                al[6] = -5.28
            if al[10] < -5.53888:
                a0[10].fill_(-5.53888)
                al[10] = -5.53888
            if al[14] < -5.53888:
                a0[14].fill_(-5.53888)
                al[14] = -5.53888

            # Left pair (FL + RL)
            qt_fl_t = 0.65 + 0.25 * al[1]
            qc_fl_t = -1.44 + 0.25 * al[2]
            qt_rl_t = 0.87 + 0.25 * al[9]
            qc_rl_t = -1.37528 + 0.25 * al[10]
            qt_fl_p = self.q0_list[1] + c60[10] + 0.6 * c60[26]
            qc_fl_p = self.q0_list[2] + c60[11] + 0.6 * c60[27]
            qt_rl_p = self.q0_list[9] + c60[18] + 0.6 * c60[34]
            qc_rl_p = self.q0_list[10] + c60[19] + 0.6 * c60[35]
            safe_l = (
                qt_fl_t < 0.85
                and qt_rl_t > 0.6
                and (qt_fl_t - qt_rl_t) < 0.1
                and qt_fl_p < 0.85
                and qt_rl_p > 0.6
                and (qt_fl_p - qt_rl_p) < 0.1
            )
            if not safe_l:
                xf_t = 0.2235 - 0.25 * math.sin(qt_fl_t) - 0.22088 * math.sin(qt_fl_t + qc_fl_t)
                zf_t = -0.25 * math.cos(qt_fl_t) - 0.22088 * math.cos(qt_fl_t + qc_fl_t)
                xr_t = -0.2235 - 0.25 * math.sin(qt_rl_t) - 0.22088 * math.sin(qt_rl_t + qc_rl_t)
                zr_t = -0.25 * math.cos(qt_rl_t) - 0.22088 * math.cos(qt_rl_t + qc_rl_t)
                dx_t = xf_t - xr_t
                dz_t = zf_t - zr_t
                d_t = math.sqrt(dx_t * dx_t + dz_t * dz_t + 1e-12)
                xf_p = 0.2235 - 0.25 * math.sin(qt_fl_p) - 0.22088 * math.sin(qt_fl_p + qc_fl_p)
                zf_p = -0.25 * math.cos(qt_fl_p) - 0.22088 * math.cos(qt_fl_p + qc_fl_p)
                xr_p = -0.2235 - 0.25 * math.sin(qt_rl_p) - 0.22088 * math.sin(qt_rl_p + qc_rl_p)
                zr_p = -0.25 * math.cos(qt_rl_p) - 0.22088 * math.cos(qt_rl_p + qc_rl_p)
                dx_p = xf_p - xr_p
                dz_p = zf_p - zr_p
                d_p = math.sqrt(dx_p * dx_p + dz_p * dz_p + 1e-12)
                d_min = d_t if d_t <= d_p else d_p
                if d_min < 0.205:
                    if d_t <= d_p:
                        gf = (dx_t * zf_t + dz_t * (0.2235 - xf_t)) / d_t
                        gr = (-dx_t * zr_t - dz_t * (-0.2235 - xr_t)) / d_t
                    else:
                        gf = (dx_p * zf_p + dz_p * (0.2235 - xf_p)) / d_p
                        gr = (-dx_p * zr_p - dz_p * (-0.2235 - xr_p)) / d_p
                    gn = math.sqrt(gf * gf + gr * gr + 1e-8)
                    push = 4.0 * max(0.0, 0.188 - d_min) + 0.8 * (0.205 - d_min)
                    a0[1].fill_(al[1] + push * (gf / gn))
                    a0[9].fill_(al[9] + push * (gr / gn))

            # Right pair (FR + RR)
            qt_fr_t = 0.65 + 0.25 * al[5]
            qc_fr_t = -1.44 + 0.25 * al[6]
            qt_rr_t = 0.87 + 0.25 * al[13]
            qc_rr_t = -1.37528 + 0.25 * al[14]
            qt_fr_p = self.q0_list[5] + c60[14] + 0.6 * c60[30]
            qc_fr_p = self.q0_list[6] + c60[15] + 0.6 * c60[31]
            qt_rr_p = self.q0_list[13] + c60[22] + 0.6 * c60[38]
            qc_rr_p = self.q0_list[14] + c60[23] + 0.6 * c60[39]
            safe_r = (
                qt_fr_t < 0.85
                and qt_rr_t > 0.6
                and (qt_fr_t - qt_rr_t) < 0.1
                and qt_fr_p < 0.85
                and qt_rr_p > 0.6
                and (qt_fr_p - qt_rr_p) < 0.1
            )
            if not safe_r:
                xf_t0 = 0.2235 - 0.25 * math.sin(qt_fr_t) - 0.22088 * math.sin(qt_fr_t + qc_fr_t)
                zf_t0 = -0.25 * math.cos(qt_fr_t) - 0.22088 * math.cos(qt_fr_t + qc_fr_t)
                xr_t0 = -0.2235 - 0.25 * math.sin(qt_rr_t) - 0.22088 * math.sin(qt_rr_t + qc_rr_t)
                zr_t0 = -0.25 * math.cos(qt_rr_t) - 0.22088 * math.cos(qt_rr_t + qc_rr_t)
                dx_t0 = xf_t0 - xr_t0
                dz_t0 = zf_t0 - zr_t0
                d_t0 = math.sqrt(dx_t0 * dx_t0 + dz_t0 * dz_t0 + 1e-12)
                xf_p0 = 0.2235 - 0.25 * math.sin(qt_fr_p) - 0.22088 * math.sin(qt_fr_p + qc_fr_p)
                zf_p0 = -0.25 * math.cos(qt_fr_p) - 0.22088 * math.cos(qt_fr_p + qc_fr_p)
                xr_p0 = -0.2235 - 0.25 * math.sin(qt_rr_p) - 0.22088 * math.sin(qt_rr_p + qc_rr_p)
                zr_p0 = -0.25 * math.cos(qt_rr_p) - 0.22088 * math.cos(qt_rr_p + qc_rr_p)
                dx_p0 = xf_p0 - xr_p0
                dz_p0 = zf_p0 - zr_p0
                d_p0 = math.sqrt(dx_p0 * dx_p0 + dz_p0 * dz_p0 + 1e-12)
                d_min0 = d_t0 if d_t0 <= d_p0 else d_p0
                if d_min0 < 0.205:
                    if d_t0 <= d_p0:
                        gf2 = (dx_t0 * zf_t0 + dz_t0 * (0.2235 - xf_t0)) / d_t0
                        gr2 = (-dx_t0 * zr_t0 - dz_t0 * (-0.2235 - xr_t0)) / d_t0
                    else:
                        gf2 = (dx_p0 * zf_p0 + dz_p0 * (0.2235 - xf_p0)) / d_p0
                        gr2 = (-dx_p0 * zr_p0 - dz_p0 * (-0.2235 - xr_p0)) / d_p0
                    gn0 = math.sqrt(gf2 * gf2 + gr2 * gr2 + 1e-8)
                    push0 = 4.0 * max(0.0, 0.188 - d_min0) + 0.8 * (0.205 - d_min0)
                    a0[5].fill_(al[5] + push0 * (gf2 / gn0))
                    a0[13].fill_(al[13] + push0 * (gr2 / gn0))

        if obs_1d:
            return self.act_out.reshape(16)
        return self.act_out.clone()


def _verify_spin_gain(ts_pol: torch.jit.ScriptModule, low_wz_gain: float = 1.3) -> None:
    """Confirm wz gain activates when |vx|<0.1 & |vy|<0.1 and stays off for lateral/forward."""
    ts_pol.reset()
    obs_spin = torch.zeros(1, 360)
    for k in range(6):
        obs_spin[0, 3 * k : 3 * k + 3] = torch.tensor([0.0, 0.0, -0.5])
        obs_spin[0, 36 + 3 * k : 36 + 3 * k + 3] = torch.tensor([0.0, 0.0, -1.0])
    with torch.no_grad():
        _ = ts_pol(obs_spin)
        scaled_wz = float(ts_pol.x_low[0, 17].item())
        exp_scaled = -0.5 * float(low_wz_gain)
        assert abs(scaled_wz - exp_scaled) < 1e-5, f"Expected scaled wz {exp_scaled}, got {scaled_wz}"

        obs_lat = obs_spin.clone()
        for k in range(6):
            obs_lat[0, 3 * k : 3 * k + 3] = torch.tensor([0.0, 0.5, -0.5])
        ts_pol.reset()
        _ = ts_pol(obs_lat)
        unscaled_wz = float(ts_pol.x_low[0, 17].item())
        assert abs(unscaled_wz - (-0.5)) < 1e-5, f"Expected unscaled wz -0.5, got {unscaled_wz}"


def _load_stair_and_vest(
    stair_path: Path | None,
    vest_path: Path | None,
    stage3: torch.jit.ScriptModule | None,
) -> tuple[torch.nn.Module, Tensor, Tensor, Tensor, torch.nn.Module]:
    if vest_path is not None:
        m_v = torch.jit.load(str(vest_path), map_location="cpu").eval()
        if hasattr(m_v, "inner") and hasattr(m_v.inner, "inner") and hasattr(m_v.inner.inner, "vest"):
            v_mod = m_v.inner.inner.vest
            vest_net = v_mod.backbone if hasattr(v_mod, "backbone") else v_mod
        elif hasattr(m_v, "vest_net"):
            vest_net = m_v.vest_net
        else:
            vest_net = m_v
    elif stage3 is not None:
        vest_net = stage3.vest_net
    else:
        raise ValueError("Must provide --vest or --stage3")

    if stair_path is not None:
        m_s = torch.jit.load(str(stair_path), map_location="cpu").eval()
        if (
            hasattr(m_s, "inner")
            and hasattr(m_s.inner, "inner")
            and hasattr(m_s.inner.inner, "inner")
            and hasattr(m_s.inner.inner.inner, "stair")
        ):
            st = m_s.inner.inner.inner.stair
            return st.inner, st.g, st.r, st.leg, vest_net
        if hasattr(m_s, "stair_net") and hasattr(m_s, "stair_g"):
            return m_s.stair_net, m_s.stair_g, m_s.stair_r, m_s.stair_leg, vest_net
        if stage3 is not None and hasattr(stage3, "stair_g"):
            return m_s, stage3.stair_g, stage3.stair_r, stage3.stair_leg, vest_net
        stair_g = torch.zeros(16, dtype=torch.float32)
        stair_r = torch.ones(16, dtype=torch.float32)
        stair_leg = torch.tensor([True, True, True, False] * 4, dtype=torch.bool)
        return m_s, stair_g, stair_r, stair_leg, vest_net
    if stage3 is not None:
        return stage3.stair_net, stage3.stair_g, stage3.stair_r, stage3.stair_leg, vest_net
    raise ValueError("Must provide --stair or --stage3")


def main() -> None:
    repo_root = V2_DIR.parents[3] if len(V2_DIR.parents) > 3 else V2_DIR.parent
    ap = argparse.ArgumentParser(description="Build V3_LOW_COMBO / V3_MANUAL composite.")
    ap.add_argument("--low", type=Path, default=repo_root / "temp/eval_combined_v2/base_ring360/final.pt")
    ap.add_argument("--stage3", type=Path, default=V2_DIR / "FINAL_V2_STAGE3_SMOOTH/final.pt")
    ap.add_argument("--mid", type=Path, default=None)
    ap.add_argument("--high", type=Path, default=None)
    ap.add_argument("--stair", type=Path, default=None)
    ap.add_argument("--vest", type=Path, default=None)
    ap.add_argument("--deploy-template", type=Path, default=V2_DIR / "FINAL_V2_STAGE3_SMOOTH/deploy.yaml")
    ap.add_argument("--out", type=Path, default=V2_DIR / "runs/V3_LOW_COMBO")
    ap.add_argument("--low-wz-gain", type=float, default=1.3)
    ap.add_argument("--gsw-v-up", type=float, default=None)
    ap.add_argument("--gsw-v-dn", type=float, default=None)
    ap.add_argument("--gsw-vh-dn-max", type=float, default=None)
    ap.add_argument("--gsw-fade", type=int, default=None)
    ap.add_argument("--gr-v-up", type=float, default=None)
    ap.add_argument("--gr-v-dn", type=float, default=None)
    ap.add_argument("--gr-vh-up-min", type=float, default=None)
    ap.add_argument("--gr-vh-up-rough", type=float, default=None)
    ap.add_argument("--gr-r-on", type=float, default=None)
    ap.add_argument("--gr-r-emerg", type=float, default=None)
    ap.add_argument("--gr-fade", type=int, default=None)
    ap.add_argument("--mid-vx-cap", type=float, default=None)
    ap.add_argument("--st-v-max", type=float, default=None)
    ap.add_argument("--skip-scrub", action="store_true")
    args = ap.parse_args()

    roll_net = torch.jit.load(str(args.low), map_location="cpu").eval()
    stage3 = (
        torch.jit.load(str(args.stage3), map_location="cpu").eval() if args.stage3 and args.stage3.is_file() else None
    )

    if args.mid is not None:
        mid_net = torch.jit.load(str(args.mid), map_location="cpu").eval()
    elif stage3 is not None:
        mid_net = stage3.mid_net
    else:
        raise ValueError("Must provide --mid or --stage3")

    if args.high is not None:
        raw_high = torch.jit.load(str(args.high), map_location="cpu").eval()
        high_net = S2.HighFast(raw_high).eval()
        hf_diff = S2._verify_highfast_parity(raw_high, high_net)
        print(f"[v3_combo] HighFast parity max_diff={hf_diff:.2e}", flush=True)
    elif stage3 is not None:
        high_net = stage3.high_net
    else:
        raise ValueError("Must provide --high or --stage3")

    stair_net, stair_g, stair_r, stair_leg, vest_net = _load_stair_and_vest(args.stair, args.vest, stage3)

    def _pick(val, attr: str, default):
        if val is not None:
            return val
        if stage3 is not None and hasattr(stage3, attr):
            return getattr(stage3, attr)
        return default

    gsw_fade = (
        int(args.gsw_fade) if args.gsw_fade is not None else int(round(1.0 / float(_pick(None, "gsw_step_w", 0.1))))
    )
    gr_fade = int(args.gr_fade) if args.gr_fade is not None else int(round(1.0 / float(_pick(None, "gr_step_w", 0.05))))

    pol = V3LowComboPolicy(
        roll_net=roll_net,
        mid_net=mid_net,
        high_net=high_net,
        stair_net=stair_net,
        vest_net=vest_net,
        stair_g=stair_g,
        stair_r=stair_r,
        stair_leg=stair_leg,
        low_wz_gain=args.low_wz_gain,
        gsw_v_up=float(_pick(args.gsw_v_up, "gsw_v_up", 2.5)),
        gsw_v_dn=float(_pick(args.gsw_v_dn, "gsw_v_dn", 2.1)),
        gsw_vh_dn_max=float(_pick(args.gsw_vh_dn_max, "gsw_vh_dn_max", 2.5)),
        gsw_fade=gsw_fade,
        gr_v_up=float(_pick(args.gr_v_up, "gr_v_up", 7.5)),
        gr_v_dn=float(_pick(args.gr_v_dn, "gr_v_dn", 6.5)),
        gr_vh_up_min=float(_pick(args.gr_vh_up_min, "gr_vh_up_min", 4.6)),
        gr_vh_up_rough=float(_pick(args.gr_vh_up_rough, "gr_vh_up_rough", 4.6)),
        gr_r_on=float(args.gr_r_on) if args.gr_r_on is not None else 0.95,
        gr_r_emerg=float(args.gr_r_emerg) if args.gr_r_emerg is not None else 1.60,
        gr_fade=gr_fade,
        mid_vx_cap=float(_pick(args.mid_vx_cap, "mid_vx_cap", 7.5)),
        st_v_max=float(_pick(args.st_v_max, "st_v_max", 2.2)),
    ).eval()
    for p in pol.parameters():
        p.requires_grad_(False)
    S2._verify_zero_std(pol)

    args.out.mkdir(parents=True, exist_ok=True)
    raw_pt = args.out / "_raw_final.pt"
    final_pt = args.out / "final.pt"
    scripted = torch.jit.script(pol)
    scripted.save(str(raw_pt))
    if args.skip_scrub:
        raw_pt.replace(final_pt)
    else:
        try:
            S2._run_tsscrub(raw_pt, final_pt)
        finally:
            raw_pt.unlink(missing_ok=True)

    ts_pol = torch.jit.load(str(final_pt), map_location="cpu").eval()
    S2._verify_zero_std(ts_pol)
    S2._verify_io_and_reset(ts_pol)
    _verify_spin_gain(ts_pol, low_wz_gain=args.low_wz_gain)

    weights_pt = args.out / "final_weights.pt"
    torch.save(ts_pol.state_dict(), str(weights_pt))

    dep = yaml.safe_load(args.deploy_template.read_text(encoding="utf-8")) or {}
    tw = dep.setdefault("twist_command", {})
    tw["lin_vel_x"] = [-1.5, 11.0]
    tw["lin_vel_y"] = [-0.5, 0.5]
    tw["ang_vel_z"] = [-0.5, 0.5]
    dep["policy_state"] = {
        "stateful": True,
        "kind": "v3_low_combo_4net_fast_composite",
        "num_buffers": sum(1 for _ in ts_pol.buffers()),
        "state_size": sum(int(b.numel()) for b in ts_pol.buffers()),
        "reset_method": "reset",
    }
    deploy_out = args.out / "deploy.yaml"
    deploy_out.write_text(yaml.safe_dump(dep, sort_keys=False), encoding="utf-8")

    scrub_tsv = S2.DEFAULT_SCRUB_TSV if S2.DEFAULT_SCRUB_TSV.is_file() else Path("./workspace/local_scrub.tsv")
    if not args.skip_scrub:
        S2._check_zero_leaks(final_pt, [deploy_out], scrub_tsv)

    bench = S2._bench_x86_1thread(ts_pol)
    sha = hashlib.sha256(final_pt.read_bytes()).hexdigest()
    print(f"[v3_combo] saved {final_pt} ({final_pt.stat().st_size} B, sha256={sha[:12]})")
    print("[v3_combo] zero_std=OK | auto_reset=OK | spin_wz_gain=OK")
    print(f"[v3_combo] x86 1-thread bench: {bench}")


if __name__ == "__main__":
    main()
