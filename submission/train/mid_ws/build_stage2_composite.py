#!/usr/bin/env python3
"""Assemble Stage 2 clean fastpath-native 4-net composite (V2_STAGE2_MANUAL).

Architecture (4 experts + vest_net, NO lat_net, NO MirrorFast, NO PushFast):
  - low_net   : V2_LOW (0..3 m/s roll + lateral + spin + push; native sym_loss)
  - mid_net   : V2_MID (1.8..7.5 m/s mid-speed; native sym_loss)
  - high_net  : HighFast(V2_HIGH_R2) (TCN Conv1d -> index_select + F.linear)
  - stair_net : winning stair MLP (+ optional StairCleanWrap g/r/leg adapter)
  - vest_net  : velocity estimator from gear_composite_final.pt

Switchers & Outer Scalar-Float Wrappers:
  - LowFast (low <-> mid): v_up=2.5, v_dn=2.1, vh_dn_max=2.5, fade=10, smoothstep
  - RoughFast (mid <-> high): v_up=7.5, v_dn=6.5, vh_up_min=6.0, vh_up_rough=5.5,
      r_on=0.95, r_emerg=1.65, fade=12, smoothstep (NO glass_smooth override!)
  - Outer wrappers: DownshiftFast, vest_net, LaunchFast (feeds vh_ext to LowFast &
      RoughFast), StairRouterFast (|v_est| < 2.2), PayloadFast, YawFast, GuardFast,
      SmoothFast, PitchFast, HoldFast, and sagittal sc_barrier.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor, nn
from torch.autograd import profiler

V2_DIR = Path(__file__).resolve().parent
SF28_DIR = V2_DIR.parent
TSSCRUB_PATH = (
    (V2_DIR / "score" / "tsscrub.py")
    if (V2_DIR / "score" / "tsscrub.py").is_file()
    else (SF28_DIR / "score" / "tsscrub.py")
)
DEFAULT_SCRUB_TSV = (
    (SF28_DIR / "local_scrub.tsv")
    if (SF28_DIR / "local_scrub.tsv").is_file()
    else (SF28_DIR.parent / "local_scrub.tsv")
)

DEFAULT_Q0: tuple[float, ...] = (
    0.0,
    0.65,
    -1.44,
    0.0,
    0.0,
    0.65,
    -1.44,
    0.0,
    0.0,
    0.87,
    -1.37528,
    0.0,
    0.0,
    0.87,
    -1.37528,
    0.0,
)
CURR_IDX: tuple[int, ...] = (
    15,
    16,
    17,
    33,
    34,
    35,
    51,
    52,
    53,
    *range(134, 150),
    *range(230, 246),
    *range(326, 342),
    357,
    358,
    359,
)
LEG_IDX: tuple[int, ...] = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)
W_IDX: tuple[int, ...] = (3, 7, 11, 15)
HOLD_LEG_TGT: tuple[float, ...] = (
    0.0,
    -1.4,
    0.16,
    0.0,
    -1.4,
    0.16,
    0.0,
    1.72,
    1.10,
    0.0,
    1.72,
    1.10,
)


def _im2col_idx(c_in: int, k: int, s: int, l_in: int) -> tuple[Tensor, int]:
    l_out = (l_in - k) // s + 1
    idx = torch.empty(l_out, c_in * k, dtype=torch.long)
    for l in range(l_out):
        for c in range(c_in):
            for j in range(k):
                idx[l, c * k + j] = (s * l + j) * c_in + c
    return idx.reshape(-1), l_out


class HighFast(nn.Module):
    """Conv1d -> index_select + F.linear fast TCN sprint expert."""

    def __init__(self, hn: nn.Module, strides: tuple[int, int, int] = (2, 2, 1), l_in: int = 25) -> None:
        super().__init__()
        enc = hn.enc
        l_out: list[int] = []
        ks: list[int] = []
        cur = l_in
        for i, name in enumerate(("c1", "c2", "c3")):
            conv = getattr(enc, name)
            o, c, k = conv.weight.shape
            idx, lo = _im2col_idx(c, k, strides[i], cur)
            self.register_buffer(f"ix{i + 1}", idx)
            self.register_buffer(f"cw{i + 1}", conv.weight.detach().reshape(o, c * k).contiguous().clone())
            self.register_buffer(f"cb{i + 1}", conv.bias.detach().clone())
            l_out.append(lo)
            ks.append(c * k)
            cur = lo
        self.n1, self.n2, self.n3 = l_out
        self.k1, self.k2, self.k3 = ks
        o3 = enc.c3.weight.shape[0]
        fw = enc.fc.weight.detach()
        perm = torch.empty(o3 * self.n3, dtype=torch.long)
        for l in range(self.n3):
            for c in range(o3):
                perm[l * o3 + c] = c * self.n3 + l
        self.register_buffer("fw", fw[:, perm].contiguous().clone())
        self.register_buffer("fb", enc.fc.bias.detach().clone())
        self.register_buffer("w0", hn.l0.weight.detach().clone())
        self.register_buffer("b0", hn.l0.bias.detach().clone())
        self.register_buffer("wz", hn.wz.weight.detach().clone())
        self.register_buffer("w1", hn.l1.weight.detach().clone())
        self.register_buffer("b1", hn.l1.bias.detach().clone())
        self.register_buffer("w2", hn.l2.weight.detach().clone())
        self.register_buffer("b2", hn.l2.bias.detach().clone())
        self.register_buffer("w3", hn.l3.weight.detach().clone())
        self.register_buffer("b3", hn.l3.bias.detach().clone())

    def forward(self, obs: Tensor, ring25: Tensor) -> Tensor:
        x = ring25.reshape(-1).index_select(0, self.ix1).view(self.n1, self.k1)
        h = F.elu(F.linear(x, self.cw1, self.cb1), 1.0)
        h = F.elu(F.linear(h.reshape(-1).index_select(0, self.ix2).view(self.n2, self.k2), self.cw2, self.cb2), 1.0)
        h = F.elu(F.linear(h.reshape(-1).index_select(0, self.ix3).view(self.n3, self.k3), self.cw3, self.cb3), 1.0)
        z = F.linear(h.reshape(1, -1), self.fw, self.fb)
        a = F.elu(F.linear(obs, self.w0, self.b0) + F.linear(z, self.wz), 1.0)
        a = F.elu(F.linear(a, self.w1, self.b1), 1.0)
        a = F.elu(F.linear(a, self.w2, self.b2), 1.0)
        return F.linear(a, self.w3, self.b3)


class Stage2FastPolicy(nn.Module):
    """Flat fastpath-native 4-net composite: (1, 360) -> (1, 16) with auto-reset."""

    def __init__(
        self,
        roll_net: nn.Module,
        mid_net: nn.Module,
        high_net: nn.Module,
        stair_net: nn.Module,
        vest_net: nn.Module,
        stair_g: Tensor,
        stair_r: Tensor,
        stair_leg: Tensor,
        *,
        gsw_v_up: float = 2.5,
        gsw_v_dn: float = 2.1,
        gsw_vh_dn_max: float = 2.5,
        gsw_fade: int = 10,
        gr_v_up: float = 7.5,
        gr_v_dn: float = 6.5,
        gr_vh_up_min: float = 6.0,
        gr_vh_up_rough: float = 5.5,
        gr_r_on: float = 0.95,
        gr_r_emerg: float = 1.65,
        gr_fade: int = 12,
        mid_vx_cap: float = 7.5,
        st_v_max: float = 2.2,
    ) -> None:
        super().__init__()
        self.roll_net = roll_net
        self.mid_net = mid_net
        self.high_net = high_net
        self.stair_net = stair_net
        self.vest_net = vest_net

        # Hyperparameters (scalar floats for zero-overhead TorchScript execution)
        self.gsw_v_up: float = float(gsw_v_up)
        self.gsw_v_dn: float = float(gsw_v_dn)
        self.gsw_vh_dn_max: float = float(gsw_vh_dn_max)
        self.gsw_step_w: float = 1.0 / float(max(1, int(gsw_fade)))

        self.gr_v_up: float = float(gr_v_up)
        self.gr_v_dn: float = float(gr_v_dn)
        self.gr_vh_up_min: float = float(gr_vh_up_min)
        self.gr_vh_up_rough: float = float(gr_vh_up_rough)
        self.gr_r_on: float = float(gr_r_on)
        self.gr_r_emerg: float = float(gr_r_emerg)
        self.gr_step_w: float = 1.0 / float(max(1, int(gr_fade)))
        self.mid_vx_cap: float = float(mid_vx_cap)
        self.st_v_max: float = float(st_v_max)

        self.sc_barrier: bool = True
        self.smoothstep_blend: bool = True
        self.q0_list: List[float] = list(DEFAULT_Q0)

        # Static index / adapter buffers
        self.register_buffer("curr_idx", torch.tensor(CURR_IDX, dtype=torch.long))
        self.register_buffer("leg_idx", torch.tensor(LEG_IDX, dtype=torch.long))
        self.register_buffer("w_idx", torch.tensor(W_IDX, dtype=torch.long))
        self.register_buffer("hold_leg_tgt", torch.tensor(HOLD_LEG_TGT, dtype=torch.float32))
        self.register_buffer("stair_g", stair_g.detach().clone().to(dtype=torch.float32))
        self.register_buffer("stair_r", stair_r.detach().clone().to(dtype=torch.float32))
        self.register_buffer("stair_leg", stair_leg.detach().clone().to(dtype=torch.bool))

        # Mutable working & ring buffers
        self.register_buffer("x_work", torch.zeros(1, 360, dtype=torch.float32))
        self.register_buffer("x_tmp", torch.zeros(1, 360, dtype=torch.float32))
        self.register_buffer("x_tmp2", torch.zeros(1, 360, dtype=torch.float32))
        self.register_buffer("act_out", torch.zeros(1, 16, dtype=torch.float32))
        self.register_buffer("vest_feat", torch.zeros(1, 480, dtype=torch.float32))
        self.register_buffer("hist4", torch.zeros(4, 12, 16, dtype=torch.float32))
        self.register_buffer("tcn_ring", torch.zeros(50, 60, dtype=torch.float32))
        self.register_buffer("st_cmd", torch.zeros(12, 3, dtype=torch.float32))
        self.register_buffer("st_act", torch.zeros(12, 16, dtype=torch.float32))
        self.register_buffer("base_last", torch.zeros(12, 16, dtype=torch.float32))
        self.register_buffer("base_for", torch.zeros(12, dtype=torch.float32))
        self.register_buffer("sd_cmd", torch.zeros(12, 3, dtype=torch.float32))
        self.register_buffer("sd_own", torch.zeros(12, 16, dtype=torch.float32))
        self.register_buffer("yk_R_cal", torch.eye(3, dtype=torch.float32))
        self.register_buffer("sh_drift", torch.zeros(4, dtype=torch.float32))
        self.register_buffer("sh_integ", torch.zeros(4, dtype=torch.float32))
        self.register_buffer("sh_leg_cur", torch.zeros(12, dtype=torch.float32))

        # Scalar state (no tensors needed)
        self.is_reset: bool = True
        self.vest_primed: bool = False
        self.p_sd_cmd: int = 0
        self.p_sd_own: int = 0
        self.p_sr: int = 0
        self.p_gr: int = 0
        self.p_gsw: int = 0
        self.p_st: int = 0
        self.p_tcn: int = 0

        self.dc_latch: float = 0.0
        self.dc_cap: float = 99.0
        self.dc_w_prev: float = 0.0
        self.dc_active: bool = False

        self.lp_primed: bool = False
        self.lp_vh: float = 0.0
        self.lp_vh_hist: List[float] = [0.0] * 20
        self.lp_vh_ptr: int = 0
        self.lp_sp_f: float = 0.0
        self.lp_sr_f: float = 0.0
        self.lp_sp_primed: bool = False
        self.lp_tilt_f: float = 0.0
        self.lp_tilt_n: bool = False
        self.lp_e_load: float = 0.0
        self.lp_n_valid: float = 0.0
        self.lp_fast_cnt: float = 0.0
        self.lp_heavy: bool = False
        self.lp_run_t: float = 0.0
        self.lp_c_prev: float = 0.0
        self.lp_steady: float = 0.0
        self.lp_t: float = 1e9
        self.lp_rearm: float = 1e9

        self.sr_primed: bool = False
        self.sr_st_mode: bool = False
        self.sr_w_st: float = 0.0
        self.sr_c_up: float = 0.0
        self.sr_c_flat: float = 0.0
        self.sr_since_exit: float = 1e6
        self.sr_blk: float = 0.0
        self.sr_head_bad: float = 0.0
        self.sr_st_t: float = 0.0
        self.sr_psi: float = 0.0
        self.sr_psi_i: float = 0.0
        self.sr_move_t: float = 0.0
        self.sr_v_f: float = 0.0
        self.sr_vx_prev: float = 0.0
        self.sr_vx_steady: float = 0.0
        self.sr_since_fast: float = 1e6
        self.sr_walk_t: float = 0.0
        self.st_primed: bool = False

        self.pc_still: float = 0.0
        self.pc_e: float = 0.0
        self.pc_heavy: bool = False

        self.yk_primed: bool = False
        self.yk_v_ref: float = 0.0
        self.yk_psi: float = 0.0
        self.yk_psi_i: float = 0.0
        self.yk_wz_prev: float = 0.0
        self.yk_still_steps: float = 0.0
        self.yk_bias_primed: bool = False
        self.yk_tilt_primed: bool = False
        self.yk_bias_sum: List[float] = [0.0, 0.0, 0.0]
        self.yk_gyro_bias: List[float] = [0.0, 0.0, 0.0]
        self.yk_grav_sum: List[float] = [0.0, 0.0, 0.0]
        self.yk_r00: float = 1.0
        self.yk_r01: float = 0.0
        self.yk_r02: float = 0.0
        self.yk_r10: float = 0.0
        self.yk_r11: float = 1.0
        self.yk_r12: float = 0.0
        self.yk_r20: float = 0.0
        self.yk_r21: float = 0.0
        self.yk_r22: float = 1.0

        self.g2_primed: bool = False
        self.g2_gslew: float = 0.0
        self.g2_r: float = 0.0
        self.g2_v_cap: float = 11.0
        self.g2_launch_cnt: float = 0.0
        self.g2_hold_cnt: float = 0.0
        self.g2_idle_cnt: float = 0.0
        self.g2_lock: bool = False
        self.g2_lock_t: float = 0.0
        self.g2_prev: float = 0.0

        self.sd_vs: float = 0.0
        self.sd_cnt: float = 0.0
        self.sd_w: float = 0.0
        self.sd_primed: bool = False

        self.gr_primed: bool = False
        self.gr_cnt: float = 0.0
        self.gr_w: float = 0.0
        self.gr_gy_ema: float = 0.0
        self.gr_r_ema: float = 0.0
        self.gr_r_inst: float = 0.0
        self.gr_smooth_cnt: float = 0.0
        self.gr_dwell_cnt: float = 0.0
        self.gr_gear_tgt: bool = False
        self.gr_rough_latched: bool = False
        self.gr_stop_cnt: float = 0.0
        self.tcn_valid: bool = False

        self.gsw_primed: bool = False
        self.gsw_cnt: float = 0.0
        self.gsw_w: float = 0.0
        self.gsw_b_hold: float = 0.0
        self.gsw_b_quiet: float = 0.0
        self.gsw_b_done: bool = False

        self.sh_g_lp_x: float = 0.0
        self.sh_g_lp_y: float = 0.0
        self.sh_idle: float = 0.0
        self.sh_on: bool = False
        self.sh_hi_t: float = 0.0
        self.sh_is_steep: bool = False
        self.sh_aborted: bool = False

    def _reset_local(self) -> None:
        if self.vest_primed:
            self.vest_feat.zero_()
        if self.sd_primed:
            self.sd_cmd.zero_()
            self.sd_own.zero_()
        if self.sr_primed:
            self.base_last.zero_()
            self.base_for.zero_()
        if self.gr_primed or self.gsw_primed:
            self.hist4.zero_()
        if self.st_primed:
            self.st_cmd.zero_()
            self.st_act.zero_()
        if self.tcn_valid:
            self.tcn_ring.zero_()
        if self.yk_tilt_primed:
            self.yk_R_cal.copy_(torch.eye(3, dtype=self.yk_R_cal.dtype, device=self.yk_R_cal.device))
        for i in range(3):
            self.yk_bias_sum[i] = 0.0
            self.yk_gyro_bias[i] = 0.0
            self.yk_grav_sum[i] = 0.0
        self.yk_r00 = 1.0
        self.yk_r01 = 0.0
        self.yk_r02 = 0.0
        self.yk_r10 = 0.0
        self.yk_r11 = 1.0
        self.yk_r12 = 0.0
        self.yk_r20 = 0.0
        self.yk_r21 = 0.0
        self.yk_r22 = 1.0
        if self.sh_on:
            self.sh_drift.zero_()
            self.sh_integ.zero_()
            self.sh_leg_cur.zero_()
        self.sh_g_lp_x = 0.0
        self.sh_g_lp_y = 0.0

        self.p_sd_cmd = 0
        self.p_sd_own = 0
        self.p_sr = 0
        self.p_gr = 0
        self.p_gsw = 0
        self.p_st = 0
        self.p_tcn = 0

        self.dc_latch = 0.0
        self.dc_cap = 99.0
        self.dc_w_prev = 0.0
        self.dc_active = False

        self.vest_primed = False
        self.lp_primed = False
        self.lp_vh = 0.0
        for i in range(20):
            self.lp_vh_hist[i] = 0.0
        self.lp_vh_ptr = 0
        self.lp_sp_f = 0.0
        self.lp_sr_f = 0.0
        self.lp_sp_primed = False
        self.lp_tilt_f = 0.0
        self.lp_tilt_n = False
        self.lp_e_load = 0.0
        self.lp_n_valid = 0.0
        self.lp_fast_cnt = 0.0
        self.lp_heavy = False
        self.lp_run_t = 0.0
        self.lp_c_prev = 0.0
        self.lp_steady = 0.0
        self.lp_t = 1e9
        self.lp_rearm = 1e9

        self.sr_primed = False
        self.sr_st_mode = False
        self.sr_w_st = 0.0
        self.sr_c_up = 0.0
        self.sr_c_flat = 0.0
        self.sr_since_exit = 1e6
        self.sr_blk = 0.0
        self.sr_head_bad = 0.0
        self.sr_st_t = 0.0
        self.sr_psi = 0.0
        self.sr_psi_i = 0.0
        self.sr_move_t = 0.0
        self.sr_v_f = 0.0
        self.sr_vx_prev = 0.0
        self.sr_vx_steady = 0.0
        self.sr_since_fast = 1e6
        self.sr_walk_t = 0.0
        self.st_primed = False

        self.pc_still = 0.0
        self.pc_e = 0.0
        self.pc_heavy = False

        self.yk_primed = False
        self.yk_v_ref = 0.0
        self.yk_psi = 0.0
        self.yk_psi_i = 0.0
        self.yk_wz_prev = 0.0
        self.yk_still_steps = 0.0
        self.yk_bias_primed = False
        self.yk_tilt_primed = False

        self.g2_primed = False
        self.g2_gslew = 0.0
        self.g2_r = 0.0
        self.g2_v_cap = 11.0
        self.g2_launch_cnt = 0.0
        self.g2_hold_cnt = 0.0
        self.g2_idle_cnt = 0.0
        self.g2_lock = False
        self.g2_lock_t = 0.0
        self.g2_prev = 0.0

        self.sd_vs = 0.0
        self.sd_cnt = 0.0
        self.sd_w = 0.0
        self.sd_primed = False

        self.gr_primed = False
        self.gr_cnt = 0.0
        self.gr_w = 0.0
        self.gr_gy_ema = 0.0
        self.gr_r_ema = 0.0
        self.gr_r_inst = 0.0
        self.gr_smooth_cnt = 0.0
        self.gr_dwell_cnt = 0.0
        self.gr_gear_tgt = False
        self.gr_rough_latched = False
        self.gr_stop_cnt = 0.0
        self.tcn_valid = False

        self.gsw_primed = False
        self.gsw_cnt = 0.0
        self.gsw_w = 0.0
        self.gsw_b_hold = 0.0
        self.gsw_b_quiet = 0.0
        self.gsw_b_done = False

        self.sh_idle = 0.0
        self.sh_on = False
        self.sh_hi_t = 0.0
        self.sh_is_steep = False
        self.sh_aborted = False

    @torch.jit.export
    def reset(self) -> None:
        self._reset_local()
        self.is_reset = True

    def _run_high(self, x: Tensor) -> Tensor:
        curr = torch.index_select(x[0], 0, self.curr_idx)
        if not self.tcn_valid:
            self.tcn_ring.copy_(curr.unsqueeze(0).expand(50, 60))
            self.p_tcn = 0
            self.tcn_valid = True
        else:
            p = self.p_tcn
            self.tcn_ring[p].copy_(curr)
            self.tcn_ring[p + 25].copy_(curr)
            self.p_tcn = (p + 1) % 25
        p0 = self.p_tcn
        ring25 = self.tcn_ring[p0 : p0 + 25].unsqueeze(0)
        return self.high_net(x, ring25)

    def _eval_gsw(
        self,
        x: Tensor,
        vh: float,
        vx: float,
        wx_g2: float,
        wy_g2: float,
        gx_g2: float,
        gy_g2: float,
    ) -> Tensor:
        if not self.gsw_primed:
            la = x[0, 246:342].reshape(6, 16)
            self.hist4[2, 0:6].copy_(la)
            self.hist4[2, 6:12].copy_(la)
            self.hist4[3, 0:6].copy_(la)
            self.hist4[3, 6:12].copy_(la)
            self.p_gsw = 0
            self.gsw_primed = True

        if vx >= self.gsw_v_up:
            self.gsw_cnt = self.gsw_cnt + 1.0
        else:
            self.gsw_cnt = 0.0

        if self.gsw_w <= 0.01 or vx >= self.gsw_v_dn:
            self.gsw_b_done = False

        if vx < self.gsw_v_dn:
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
            x[0, 246:342].copy_(self.hist4[2, p : p + 6].reshape(-1))
            out = self.roll_net(x).reshape(1, 16)
            self.hist4[2:4, p].copy_(out[0])
            self.hist4[2:4, p + 6].copy_(out[0])
        elif w_f >= 1.0 - 1e-4:
            self.x_tmp.copy_(x)
            if self.mid_vx_cap > 0.0:
                self.x_tmp[0, 0:18:3].clamp_(max=self.mid_vx_cap)
            self.x_tmp[0, 246:342].copy_(self.hist4[3, p : p + 6].reshape(-1))
            out = self.mid_net(self.x_tmp).reshape(1, 16)
            self.hist4[2:4, p].copy_(out[0])
            self.hist4[2:4, p + 6].copy_(out[0])
        else:
            x[0, 246:342].copy_(self.hist4[2, p : p + 6].reshape(-1))
            a_r = self.roll_net(x).reshape(1, 16)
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

    def _run_stair(self, obs_sr: Tensor, sx: float, sy: float, sz: float) -> Tensor:
        if not self.st_primed:
            for i in range(6):
                self.st_cmd[i, 0].fill_(sx)
                self.st_cmd[i, 1].fill_(sy)
                self.st_cmd[i, 2].fill_(sz)
                self.st_cmd[i + 6, 0].fill_(sx)
                self.st_cmd[i + 6, 1].fill_(sy)
                self.st_cmd[i + 6, 2].fill_(sz)
            self.p_st = 0
            self.st_primed = True
        else:
            p = self.p_st
            self.st_cmd[p, 0].fill_(sx)
            self.st_cmd[p, 1].fill_(sy)
            self.st_cmd[p, 2].fill_(sz)
            self.st_cmd[p + 6, 0].fill_(sx)
            self.st_cmd[p + 6, 1].fill_(sy)
            self.st_cmd[p + 6, 2].fill_(sz)

        self.x_tmp.copy_(obs_sr)
        p0 = self.p_st
        self.x_tmp[0, 0:18].copy_(self.st_cmd[p0 : p0 + 6].reshape(-1))
        self.x_tmp[0, 246:342].copy_(self.st_act[p0 : p0 + 6].reshape(-1))
        a = self.stair_net(self.x_tmp).reshape(-1)
        self.st_act[p0].copy_(a)
        self.st_act[p0 + 6].copy_(a)
        self.p_st = (p0 + 1) % 6

        dq = self.x_tmp[0, 230:246] * 20.0
        vt = torch.clamp(a * 5.0, -45.0, 45.0)
        a_leg = a - self.stair_g * dq
        a_wh = (dq + self.stair_r * (vt - dq)) / 5.0
        return torch.where(self.stair_leg, a_leg, a_wh).unsqueeze(0)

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
            self.sh_g_lp_x = c60[6]
            self.sh_g_lp_y = c60[7]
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
            if self.gr_r_ema < 0.55:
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
        steep_lp = cap_lp < 1e5
        c0 = cap_lp if (steep_lp and c > cap_lp) else c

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
        if c0 >= 3.6 and straight and tilt0 < 0.32 and self.lp_tilt_f < 0.32:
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

        in_st = (self.sr_w_st > 0.0) or self.sr_st_mode
        if in_st or self.sr_w_st > 0.05:
            self.x_tmp2.copy_(self.x_work)
            self.x_tmp2[0, 15].fill_(ce)

        p_sr = self.p_sr
        has_base_for = float(self.base_for[p_sr : p_sr + 6].max().item()) > 0.5
        if in_st:
            vx_base = max(-0.6, min(1.2, ce))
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

        # 5. PayloadFast (no PushFast — V2_LOW handles lateral & push natively!)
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
        self.g2_prev = g_out

        # 8. SmoothFast (cmd smoothing + standstill wheel decay)
        if g_out >= 8.0:
            self.sd_vs = g_out
        else:
            self.sd_vs = self.sd_vs + max(-0.5, min(0.12, g_out - self.sd_vs))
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

        # 9. RoughFast (mid <-> highspeed) + LowFast (low <-> mid), NO ComboFast
        sd_vs = self.sd_vs
        if not self.gr_primed:
            la_gr = self.x_work[0, 246:342].reshape(6, 16)
            self.hist4[0, 0:6].copy_(la_gr)
            self.hist4[0, 6:12].copy_(la_gr)
            self.hist4[1, 0:6].copy_(la_gr)
            self.hist4[1, 6:12].copy_(la_gr)
            self.p_gr = 0
            self.gr_gy_ema = gy_g2
            self.gr_primed = True
        else:
            self.gr_gy_ema = self.gr_gy_ema + 0.038461538461538464 * (gy_g2 - self.gr_gy_ema)
        dgy_gr = gy_g2 - self.gr_gy_ema
        r_inst_gr = max(abs(dgy_gr) / 0.18, abs(wx_g2) / 4.0)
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
        r_off_eff = 0.45 if self.gr_rough_latched else 0.55
        self.gr_smooth_cnt = (self.gr_smooth_cnt + 1.0) if (r_ema_gr < r_off_eff) else 0.0
        if self.gr_dwell_cnt > 0.0:
            self.gr_dwell_cnt = self.gr_dwell_cnt - 1.0

        emerg_gr = (r_inst_gr > self.gr_r_emerg) or (sd_vs < 1.0)
        rough_trip = (r_ema_gr > self.gr_r_on) or (r_inst_gr > self.gr_r_emerg)
        dwell_ok = (self.gr_dwell_cnt <= 0.0) or emerg_gr
        # Explicit velocity-gated sprint entry (NEVER lowered to 2.0 by glass_smooth)
        vh_req = self.gr_vh_up_rough if self.gr_rough_latched else self.gr_vh_up_min
        vh_ok = vh_a >= vh_req
        n_sm_req = 125.0 if self.gr_rough_latched else 20.0

        if self.gr_gear_tgt:
            if (sd_vs < self.gr_v_dn and dwell_ok) or rough_trip:
                self.gr_gear_tgt = False
                self.gr_dwell_cnt = 25.0
                if rough_trip:
                    self.gr_rough_latched = True
                    self.gr_smooth_cnt = 0.0
        else:
            if rough_trip:
                self.gr_rough_latched = True
                self.gr_smooth_cnt = 0.0
            if dwell_ok and self.gsw_w >= 0.99 and vh_ok and self.gr_cnt >= 3.0 and self.gr_smooth_cnt >= n_sm_req:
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
            a_sub = self._eval_gsw(self.x_work, vh, sd_vs, wx_g2, wy_g2, gx_g2, gy_g2)
            self.hist4[0:2, p_gr].copy_(a_sub[0])
            self.hist4[0:2, p_gr + 6].copy_(a_sub[0])
        elif gr_w >= 1.0 - 1e-4:
            self.x_work[0, 246:342].copy_(self.hist4[1, p_gr : p_gr + 6].reshape(-1))
            a_sub = self._run_high(self.x_work).reshape(1, 16)
            self.hist4[0:2, p_gr].copy_(a_sub[0])
            self.hist4[0:2, p_gr + 6].copy_(a_sub[0])
        else:
            self.x_work[0, 246:342].copy_(self.hist4[0, p_gr : p_gr + 6].reshape(-1))
            a_low = self._eval_gsw(self.x_work, vh, sd_vs, wx_g2, wy_g2, gx_g2, gy_g2)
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

        # 11. StairRouterFast post-step (mode detection + stair blend)
        self.base_last[p_sr].copy_(self.act_out[0])
        self.base_last[p_sr + 6].copy_(self.act_out[0])
        tilt_cos = (-gz_raw) / max(1e-6, math.sqrt(gx_raw * gx_raw + gy_raw * gy_raw + gz_raw * gz_raw))
        strafe = (abs(ce) < 0.8 and abs(vy_raw) > 0.15) or (abs(ce) < 0.15 and abs(wz_u) > 0.15)
        base_on = (self.sr_w_st < 0.05) and (not strafe)
        can_stair = (ce < 3.5) and (abs(sr_v_f) < self.st_v_max)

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
            if self.sr_c_flat >= 100.0 and self.sr_st_t >= 75.0:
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
        s8_tgt = 1.0 if (self.sr_st_mode or low_speed_walk) else 0.0
        self.sr_w_st = max(0.0, min(1.0, self.sr_w_st + max(-0.2, min(0.2, s8_tgt - self.sr_w_st))))

        if s8_tgt > 0.5 or self.sr_w_st > 0.0:
            vx_hi_s = 1.2 if self.sr_st_mode else 1.5
            sx = max(-0.6, min(vx_hi_s, ce))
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


def _extract_stair_and_vest(stair_path: Path, vest_path: Path) -> tuple[nn.Module, Tensor, Tensor, Tensor, nn.Module]:
    m_v = torch.jit.load(str(vest_path), map_location="cpu").eval()
    if hasattr(m_v, "inner") and hasattr(m_v.inner, "inner") and hasattr(m_v.inner.inner, "vest"):
        v_mod = m_v.inner.inner.vest
        vest_net = v_mod.backbone if hasattr(v_mod, "backbone") else v_mod
    else:
        vest_net = m_v.vest_net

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
    stair_g = torch.zeros(16, dtype=torch.float32)
    stair_r = torch.ones(16, dtype=torch.float32)
    stair_leg = torch.tensor([True, True, True, False] * 4, dtype=torch.bool)
    return m_s, stair_g, stair_r, stair_leg, vest_net


def _verify_zero_std(mod: nn.Module) -> None:
    bad = [n for n, _ in list(mod.named_parameters()) + list(mod.named_buffers()) if "std" in n.lower()]
    if bad:
        raise RuntimeError(f"Found prohibited 'std' tensors: {bad}")


def _verify_highfast_parity(raw_high: nn.Module, high_fast: HighFast) -> float:
    gen = torch.Generator(device="cpu").manual_seed(42)
    max_diff = 0.0
    if hasattr(raw_high, "reset"):
        raw_high.reset()
    ring = torch.zeros(1, 25, 60)
    with torch.no_grad():
        for step in range(30):
            obs = torch.randn(1, 360, generator=gen) * 0.4
            if step == 0:
                obs[0, 326:342] = 0.0
            else:
                obs[0, 326:342] = 0.2 + 0.05 * torch.randn(16, generator=gen)
            curr = obs[0, list(CURR_IDX)]
            if step == 0:
                ring.copy_(curr.view(1, 1, 60).expand(1, 25, 60))
            else:
                ring = torch.cat((ring[:, 1:, :], curr.view(1, 1, 60)), dim=1)
            y_ref = raw_high(obs)
            y_fast = high_fast(obs, ring)
            max_diff = max(max_diff, float((y_ref - y_fast).abs().max().item()))
    if max_diff >= 1e-4:
        raise RuntimeError(f"HighFast parity diff too large: {max_diff}")
    return max_diff


def _verify_io_and_reset(ts_pol: torch.jit.ScriptModule) -> None:
    gen = torch.Generator(device="cpu").manual_seed(123)
    with torch.no_grad():
        obs1 = torch.randn(1, 360, generator=gen) * 0.25
        obs1[0, 326:342] = 0.0
        obs2 = torch.randn(1, 360, generator=gen) * 0.25
        obs2[0, 326:342] = 0.2
        obs_r = obs1.clone()
        obs_r[0, 326:342] = 0.0

        ts_pol.reset()
        y_a1 = ts_pol(obs1)
        assert y_a1.shape == (1, 16), f"Expected (1,16), got {tuple(y_a1.shape)}"
        y_a2 = ts_pol(obs2)

        # Auto-reset when last_action == 0 must match explicit reset()
        y_b1 = ts_pol(obs_r)
        y_b2 = ts_pol(obs2)
        d1 = float((y_a1 - y_b1).abs().max().item())
        d2 = float((y_a2 - y_b2).abs().max().item())
        if d1 != 0.0 or d2 != 0.0:
            raise RuntimeError(f"Auto-reset parity failed: d1={d1}, d2={d2}")

        y_1d = ts_pol(obs_r.reshape(360))
        assert y_1d.shape == (16,), f"Expected (16,), got {tuple(y_1d.shape)}"


def _bench_x86_1thread(ts_pol: torch.jit.ScriptModule) -> dict[str, Any]:
    prev_t = torch.get_num_threads()
    torch.set_num_threads(1)
    res: dict[str, Any] = {}
    try:
        obs_low = torch.zeros(1, 360)
        for k in range(6):
            obs_low[0, 3 * k : 3 * k + 3] = torch.tensor([1.8, 0.0, 0.0])
            obs_low[0, 36 + 3 * k : 36 + 3 * k + 3] = torch.tensor([0.0, 0.0, -1.0])
            obs_low[0, 246 + 16 * k : 246 + 16 * k + 16] = 0.2

        def _measure(label: str, fn) -> tuple[float, float, int]:
            with torch.no_grad():
                for _ in range(50):
                    fn()
                ts = []
                for _ in range(300):
                    t0 = time.perf_counter_ns()
                    fn()
                    ts.append(time.perf_counter_ns() - t0)
                with profiler.profile() as prof:
                    for _ in range(30):
                        fn()
                ops = int(round(sum(e.count / 30.0 for e in prof.key_averages())))
            return round(float(np.median(ts)) / 1e3, 1), round(float(np.percentile(ts, 99)) / 1e3, 1), ops

        ts_pol.reset()
        m, p99, ops = _measure("low", lambda: ts_pol(obs_low))
        res["low"] = {"med_us": m, "p99_us": p99, "ops": ops}

        obs_mid = obs_low.clone()
        for k in range(6):
            obs_mid[0, 3 * k : 3 * k + 3] = torch.tensor([5.0, 0.0, 0.0])
        ts_pol.reset()
        ts_pol.gsw_w = 1.0
        m, p99, ops = _measure("mid", lambda: ts_pol(obs_mid))
        res["mid"] = {"med_us": m, "p99_us": p99, "ops": ops}

        obs_hi = obs_low.clone()
        for k in range(6):
            obs_hi[0, 3 * k : 3 * k + 3] = torch.tensor([10.0, 0.0, 0.0])
        ts_pol.reset()
        ts_pol.gsw_w = 1.0
        ts_pol.gr_gear_tgt = True
        ts_pol.gr_w = 1.0
        m, p99, ops = _measure("high", lambda: ts_pol(obs_hi))
        res["high"] = {"med_us": m, "p99_us": p99, "ops": ops}

        ts_pol.reset()
        ts_pol.gsw_w = 1.0
        ts_pol.gr_gear_tgt = True
        ts_pol.gr_w = 0.5

        def _xfade():
            ts_pol.gr_w = 0.5
            ts_pol(obs_hi)

        m, p99, ops = _measure("xfade_mid_high", _xfade)
        res["xfade_mid_high"] = {"med_us": m, "p99_us": p99, "ops": ops}
    finally:
        torch.set_num_threads(prev_t)
    return res


def _run_tsscrub(raw_pt: Path, final_pt: Path) -> None:
    if not TSSCRUB_PATH.is_file():
        raise FileNotFoundError(f"tsscrub.py not found at {TSSCRUB_PATH}")
    subprocess.run([sys.executable, str(TSSCRUB_PATH), str(raw_pt), str(final_pt)], check=True)


def _check_zero_leaks(pt_path: Path, extra_files: Sequence[Path], scrub_tsv: Path) -> None:
    terms: list[str] = []
    if scrub_tsv.is_file():
        for raw in scrub_tsv.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            old = raw.split("\t")[0]
            if old:
                terms.append(old)
    user = os.environ.get("USER", "")
    if user:
        terms.append(user)
    hits: list[str] = []
    with zipfile.ZipFile(pt_path, "r") as zf:
        for info in zf.infolist():
            if info.filename.endswith(".debug_pkl"):
                hits.append(f"debug_pkl:{info.filename}")
            data = zf.read(info.filename)
            for t in terms:
                if re.search(re.escape(t), info.filename, re.I):
                    hits.append(f"zipname({t}):{info.filename}")
                if re.search(re.escape(t.encode("utf-8")), data, re.I):
                    hits.append(f"zipdata({t}):{info.filename}")
    for fp in extra_files:
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for t in terms:
                if re.search(re.escape(t), txt, re.I):
                    hits.append(f"file({fp.name},{t})")
    if hits:
        raise RuntimeError("Scrub leak check failed: " + ", ".join(hits[:10]))


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Stage 2 clean 4-net fastpath composite.")
    ap.add_argument("--low", required=True, type=Path)
    ap.add_argument("--mid", required=True, type=Path)
    ap.add_argument("--high", required=True, type=Path)
    ap.add_argument("--stair", required=True, type=Path)
    ap.add_argument("--vest", required=True, type=Path)
    ap.add_argument("--deploy-template", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--gsw-v-up", type=float, default=2.5)
    ap.add_argument("--gsw-v-dn", type=float, default=2.1)
    ap.add_argument("--gsw-vh-dn-max", type=float, default=2.5)
    ap.add_argument("--gr-v-up", type=float, default=7.5)
    ap.add_argument("--gr-v-dn", type=float, default=6.5)
    ap.add_argument("--gr-vh-up-min", type=float, default=6.0)
    ap.add_argument("--gr-vh-up-rough", type=float, default=5.5)
    ap.add_argument("--gr-r-on", type=float, default=0.95)
    ap.add_argument("--gr-r-emerg", type=float, default=1.65)
    ap.add_argument("--gr-fade", type=int, default=12)
    ap.add_argument("--mid-vx-cap", type=float, default=7.5)
    ap.add_argument("--st-v-max", type=float, default=2.2)
    ap.add_argument("--skip-scrub", action="store_true")
    args = ap.parse_args()

    roll_net = torch.jit.load(str(args.low), map_location="cpu").eval()
    mid_net = torch.jit.load(str(args.mid), map_location="cpu").eval()
    raw_high = torch.jit.load(str(args.high), map_location="cpu").eval()
    high_fast = HighFast(raw_high).eval()
    hf_diff = _verify_highfast_parity(raw_high, high_fast)
    stair_net, stair_g, stair_r, stair_leg, vest_net = _extract_stair_and_vest(args.stair, args.vest)

    pol = Stage2FastPolicy(
        roll_net=roll_net,
        mid_net=mid_net,
        high_net=high_fast,
        stair_net=stair_net,
        vest_net=vest_net,
        stair_g=stair_g,
        stair_r=stair_r,
        stair_leg=stair_leg,
        gsw_v_up=args.gsw_v_up,
        gsw_v_dn=args.gsw_v_dn,
        gsw_vh_dn_max=args.gsw_vh_dn_max,
        gr_v_up=args.gr_v_up,
        gr_v_dn=args.gr_v_dn,
        gr_vh_up_min=args.gr_vh_up_min,
        gr_vh_up_rough=args.gr_vh_up_rough,
        gr_r_on=args.gr_r_on,
        gr_r_emerg=args.gr_r_emerg,
        gr_fade=args.gr_fade,
        mid_vx_cap=args.mid_vx_cap,
        st_v_max=args.st_v_max,
    ).eval()
    for p in pol.parameters():
        p.requires_grad_(False)
    _verify_zero_std(pol)

    args.out.mkdir(parents=True, exist_ok=True)
    raw_pt = args.out / "_raw_final.pt"
    final_pt = args.out / "final.pt"
    scripted = torch.jit.script(pol)
    scripted.save(str(raw_pt))
    if args.skip_scrub:
        raw_pt.replace(final_pt)
    else:
        try:
            _run_tsscrub(raw_pt, final_pt)
        finally:
            raw_pt.unlink(missing_ok=True)

    ts_pol = torch.jit.load(str(final_pt), map_location="cpu").eval()
    _verify_zero_std(ts_pol)
    _verify_io_and_reset(ts_pol)

    weights_pt = args.out / "final_weights.pt"
    torch.save(ts_pol.state_dict(), str(weights_pt))
    ts_reloaded = torch.jit.load(str(final_pt), map_location="cpu").eval()
    ts_reloaded.load_state_dict(torch.load(str(weights_pt), map_location="cpu", weights_only=True))

    dep = yaml.safe_load(args.deploy_template.read_text(encoding="utf-8")) or {}
    tw = dep.setdefault("twist_command", {})
    tw["lin_vel_x"] = [-1.5, 11.0]
    tw["lin_vel_y"] = [-0.5, 0.5]
    tw["ang_vel_z"] = [-0.5, 0.5]
    dep["policy_state"] = {
        "stateful": True,
        "kind": "stage2_4net_fast_composite",
        "num_buffers": sum(1 for _ in ts_pol.buffers()),
        "state_size": sum(int(b.numel()) for b in ts_pol.buffers()),
        "reset_method": "reset",
    }
    deploy_out = args.out / "deploy.yaml"
    deploy_out.write_text(yaml.safe_dump(dep, sort_keys=False), encoding="utf-8")

    scrub_tsv = DEFAULT_SCRUB_TSV if DEFAULT_SCRUB_TSV.is_file() else Path("./workspace/local_scrub.tsv")
    if not args.skip_scrub:
        _check_zero_leaks(final_pt, [deploy_out], scrub_tsv)

    bench = _bench_x86_1thread(ts_pol)
    sha = hashlib.sha256(final_pt.read_bytes()).hexdigest()
    print(f"[stage2] saved {final_pt} ({final_pt.stat().st_size} B, sha256={sha[:12]})")
    print(f"[stage2] HighFast parity max_diff={hf_diff:.2e} | zero_std=OK | auto_reset=OK")
    print(f"[stage2] x86 1-thread bench: {bench}")


if __name__ == "__main__":
    main()
