#!/usr/bin/env python3
"""T22 speed-frontier TorchScript exporter (no training required).

Preserves exact F3v7 behaviour at default parameters, and provides F3V8_BASE
preset for F3v8_halfbound frontier exploration.

Usage (from work/ with `source local.env`):
    PYTHONPATH=teacher_src:. $PY runs/T22_speed-limit/export_t22.py <out_dir> [--f3v8] [key=val ...]
"""
from pathlib import Path
from typing import Optional, Tuple
import argparse
import importlib.util
import math
import os
import shutil
import sys
import zipfile

import torch
import torch.nn as nn
import yaml

WORK = Path(__file__).resolve().parents[2]
TSRC = WORK / "teacher_src"
PKG = os.environ.get("TEACHER_PKG")
if not PKG:
    raise SystemExit("set TEACHER_PKG in local.env before running")

if str(TSRC) not in sys.path:
    sys.path.insert(0, str(TSRC))

_ef_spec = importlib.util.spec_from_file_location("export_final", TSRC / "scripts" / "export_final.py")
ef = importlib.util.module_from_spec(_ef_spec)
_ef_spec.loader.exec_module(ef)

_cpg_spec = importlib.util.spec_from_file_location("cpg_ref", TSRC / PKG / "mjlab" / "gait" / "cpg.py")
cpg_ref = importlib.util.module_from_spec(_cpg_spec)
_cpg_spec.loader.exec_module(cpg_ref)

ONE_STEP = 60
GAIT_DIM = 10
LAST_ACTION_OFFSET_FRAMES = 3 + 3 + 3 + 16 + 16

F3V8_BASE = {
    "deploy_kd_hip": 1.0,
    "deploy_kd_thigh": 0.20,
    "deploy_kd_calf": 0.05,
    "deploy_wheel_kd": 0.8,
    "zdrop_hi": 0.018,
    "hind_zdrop_hi": 0.000,
    "hind_stroke_hi": 0.60,
    "hind_phase_shift": -0.18,
    "fl_fr_split": 0.06,
    "rl_rr_split": 0.25,
    "freq_scale_hi": 1.24,
    "v_sched_lo": 3.4,
    "v_sched_hi": 4.8,
}


def _smoothstep(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    if hi <= lo:
        return (x >= hi).to(x.dtype)
    u = torch.clamp((x - lo) / (hi - lo), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


class T22GaitPolicy(nn.Module):
    """T22 parameterized TorchScript wrapper for frontier mapping."""

    theta: torch.Tensor
    r: torch.Tensor
    dr: torch.Tensor
    v_ref: torch.Tensor
    lat_ref: torch.Tensor
    latch: torch.Tensor
    psi: torch.Tensor
    psi_i: torch.Tensor
    wz_hist: torch.Tensor
    ff_hist: torch.Tensor
    gait_hist: torch.Tensor

    def __init__(
        self,
        actor: nn.Module,
        history: int,
        delta: float,
        clearance: float,
        press: float,
        freq_scale: float,
        coupling: float,
        accel: float,
        wheel_kd: float = 0.5,
        tau_stance: float = 3.0,
        accel_launch: float = 12.0,
        v_release: float = 3.2,
        tau_launch_f: float = 3.7,
        tau_launch_r: float = 6.7,
        wheel_law: float = 0.0,
        rotary: float = 2.0,
        yaw_k: float = 1.0,
        yaw_i: float = 0.25,
        hip_adduct: float = 0.2,
        hip_abduct: float = 0.5,
        zdrop: float = 0.0,
        stroke: float = 1.0,
        scale: float = 0.25,
        wheel_scale: float = 5.0,
        dt: float = 0.02,
        # Guards & remap
        cmd_lo: float = 5.0,
        cmd_k: float = 1.5,
        cmd_cap: float = 6.5,
        vx_min: float = -0.5,
        vy_max: float = 0.5,
        wz_max: float = 0.5,
        # Launch & schedule
        launch_span: float = 0.5,
        b_max: float = 3.5,
        vleg_max: float = 3.0,
        beta_min: float = 0.0,
        d_max: float = 0.16,
        rim_max: float = 0.0,
        # Speed-scheduled high-speed geometry
        v_sched_lo: float = 4.2,
        v_sched_hi: float = 5.6,
        freq_scale_hi: float = -1.0,
        stroke_hi: float = -1.0,
        clearance_hi: float = -1.0,
        hind_clearance_hi: float = -1.0,
        press_hi: float = -1.0,
        zdrop_hi: float = 999.0,
        wheel_law_hi: float = -1.0,
        wheel_bias_hi: float = 0.0,
        # Gallop-gated command cap & decoupled CPG command
        v_fast_gate: float = 99.0,
        cap_fast: float = 6.5,
        cpg_cmd_cap: float = -1.0,
        cpg_cmd_k: float = -1.0,
        hole_lo: float = 99.0,
        hole_k: float = 1.0,
        hole_boost: float = 0.0,
        # Differential hind-leg / half-bound phase
        hind_stroke_hi: float = -1.0,
        hind_phase_shift: float = 0.0,
        hind_zdrop_hi: float = 999.0,
        rl_rr_split: float = 0.0,
        fl_fr_split: float = 0.0,
        theta_init_bound: float = 0.0,
        # High-speed residual & bias levers
        raw_scale_thigh_hi: float = 1.0,
        raw_scale_calf_hi: float = 1.0,
        thigh_bias_hi: float = 0.0,
        calf_bias_hi: float = 0.0,
        # Speed-scheduled virtual joint kp inside TorchScript (deploy kp stays low at standstill)
        kp_thigh_hi: float = -1.0,
        kp_calf_hi: float = -1.0,
        v_kp_lo: float = 3.8,
        v_kp_hi: float = 5.0,
        kp_dep_thigh: float = 40.0,
        kp_dep_calf: float = 40.0,
    ):
        super().__init__()
        self.actor = actor
        self.history = int(history)
        self.delta = float(delta)
        self.clearance = float(clearance)
        self.press = float(press)
        self.freq_scale = float(freq_scale)
        self.zdrop = float(zdrop)
        self.stroke = float(stroke)
        self.coupling = float(coupling)
        self.accel = float(accel)
        self.scale = float(scale)
        self.wheel_scale = float(wheel_scale)
        self.wheel_kd = float(wheel_kd)
        self.tau_stance = float(tau_stance)
        self.accel_launch = float(accel_launch)
        self.v_release = float(v_release)
        self.tau_launch_f = float(tau_launch_f)
        self.tau_launch_r = float(tau_launch_r)
        self.wheel_law = float(wheel_law)
        self.rotary = float(rotary)
        self.yaw_k = float(yaw_k)
        self.yaw_i = float(yaw_i)
        self.hip_adduct = float(hip_adduct)
        self.hip_abduct = float(hip_abduct)
        self.hip_scale = 0.125
        self.lat_sign = float(cpg_ref.LAT_SIGN)
        self.lat_step = float(cpg_ref.LAT_STEP)
        self.dt = float(dt)
        self.action_start = LAST_ACTION_OFFSET_FRAMES * self.history

        self.cmd_lo = float(cmd_lo)
        self.cmd_k = float(cmd_k)
        self.cmd_cap = float(cmd_cap)
        self.vx_min = float(vx_min)
        self.vy_max = float(vy_max)
        self.wz_max = float(wz_max)

        self.launch_span = float(launch_span)
        self.b_max = float(b_max)
        self.vleg_max = float(vleg_max)
        self.beta_min = float(beta_min)
        self.d_max = float(d_max)
        self.rim_max = float(rim_max)

        self.v_sched_lo = float(v_sched_lo)
        self.v_sched_hi = float(v_sched_hi)
        self.freq_scale_hi = float(freq_scale_hi) if freq_scale_hi > 0.0 else float(freq_scale)
        self.stroke_hi = float(stroke_hi) if stroke_hi > 0.0 else float(stroke)
        self.clearance_hi = float(clearance_hi) if clearance_hi >= 0.0 else float(clearance)
        self.hind_clearance_hi = float(hind_clearance_hi) if hind_clearance_hi >= 0.0 else self.clearance_hi
        self.press_hi = float(press_hi) if press_hi >= 0.0 else float(press)
        self.zdrop_hi = float(zdrop_hi) if zdrop_hi < 900.0 else float(zdrop)
        self.wheel_law_hi = float(wheel_law_hi) if wheel_law_hi >= 0.0 else float(wheel_law)
        self.wheel_bias_hi = float(wheel_bias_hi)

        self.v_fast_gate = float(v_fast_gate)
        self.cap_fast = float(cap_fast)
        self.cpg_cmd_cap = float(cpg_cmd_cap) if cpg_cmd_cap > 0.0 else float(cmd_cap)
        self.cpg_cmd_k = float(cpg_cmd_k) if cpg_cmd_k > 0.0 else float(cmd_k)

        self.hole_lo = float(hole_lo)
        self.hole_k = float(hole_k)
        self.hole_boost = float(hole_boost)

        self.hind_stroke_hi = float(hind_stroke_hi) if hind_stroke_hi > 0.0 else self.stroke_hi
        self.hind_phase_shift = float(hind_phase_shift)
        self.hind_zdrop_hi = float(hind_zdrop_hi) if hind_zdrop_hi < 900.0 else self.zdrop_hi
        self.rl_rr_split = float(rl_rr_split)
        self.fl_fr_split = float(fl_fr_split)
        self.theta_init_bound = float(theta_init_bound)

        self.raw_scale_thigh_hi = float(raw_scale_thigh_hi)
        self.raw_scale_calf_hi = float(raw_scale_calf_hi)
        self.thigh_bias_hi = float(thigh_bias_hi)
        self.calf_bias_hi = float(calf_bias_hi)
        self.kp_thigh_hi = float(kp_thigh_hi)
        self.kp_calf_hi = float(kp_calf_hi)
        self.v_kp_lo = float(v_kp_lo)
        self.v_kp_hi = float(v_kp_hi)
        self.kp_dep_thigh = float(kp_dep_thigh)
        self.kp_dep_calf = float(kp_dep_calf)

        self.theta = torch.zeros(0, 4)
        self.r = torch.zeros(0)
        self.dr = torch.zeros(0)
        self.v_ref = torch.zeros(0)
        self.lat_ref = torch.zeros(0)
        self.latch = torch.zeros(0)
        self.psi = torch.zeros(0)
        self.psi_i = torch.zeros(0)
        self.wz_hist = torch.zeros(0, self.history)
        self.ff_hist = torch.zeros(0, self.history, 16)
        self.gait_hist = torch.zeros(0, self.history, GAIT_DIM)

    def _schedule(self, v: torch.Tensor, freq_s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        a = torch.clamp(v - 0.5, 0.0, 2.5)
        b = torch.clamp(v - 3.0, 0.0, self.b_max)
        f = (1.6 + 0.40 * a + 0.167 * b) * freq_s
        beta = 0.55 - 0.06 * a - 0.04 * b
        if self.beta_min > 0.0:
            beta = torch.clamp(beta, min=self.beta_min)
        g = torch.sigmoid((v - 3.03) / 0.15)
        rim_opt = -torch.logsumexp(torch.stack((-(v - 0.4) * 8.0, -(1.0 + 0.29 * v) * 8.0)), dim=0) / 8.0
        if self.rim_max > 0.0:
            rim_opt = -torch.logsumexp(torch.stack((-rim_opt * 8.0, torch.full_like(v, -self.rim_max * 8.0))), dim=0) / 8.0
        v_leg = torch.clamp(v - rim_opt, 0.1, self.vleg_max)
        d = torch.clamp(v_leg * beta / (2.0 * f), 0.02, self.d_max)
        on = torch.clamp((v - 0.3) / 0.3, 0.0, 1.0)
        return f, beta, g, d, on

    def _phase_bias(self, g: torch.Tensor) -> torch.Tensor:
        t = torch.tensor([0.0, 0.5, 0.5 + self.delta, self.delta], device=g.device)
        tr = torch.tensor([0.0, 0.9, 0.5, 0.4], device=g.device)
        ro = torch.tensor([0.0, 0.1, 0.6, 0.5], device=g.device)
        if self.rotary > 1.5:
            h = torch.tensor([
                0.0,
                self.fl_fr_split,
                0.5 + self.hind_phase_shift,
                0.5 + self.hind_phase_shift + self.rl_rr_split,
            ], device=g.device)
        else:
            h = tr + self.rotary * (ro - tr)
        return t + g.unsqueeze(1) * (h - t)

    def _gate(self) -> torch.Tensor:
        return 1.0 - self.latch * (1.0 - torch.clamp((self.v_ref - self.v_release) / self.launch_span, 0.0, 1.0))

    def _gait_obs(self, on_lat: Optional[torch.Tensor] = None) -> torch.Tensor:
        w = _smoothstep(self.v_ref, self.v_sched_lo, self.v_sched_hi)
        freq_s = self.freq_scale + w * (self.freq_scale_hi - self.freq_scale)
        _f, _b, g, _d, on = self._schedule(self.v_ref, freq_s)
        on = on * self._gate()
        if on_lat is not None:
            on = torch.max(on, on_lat)
        return torch.cat((torch.sin(self.theta), torch.cos(self.theta), on.unsqueeze(1), g.unsqueeze(1)), dim=1)

    @torch.jit.export
    def reset(self) -> None:
        self.theta = torch.zeros(0, 4)

    def _init_state(self, b: int, dev: torch.device) -> None:
        g0 = torch.ones(b, device=dev) if self.theta_init_bound > 0.5 else torch.zeros(b, device=dev)
        psi = self._phase_bias(g0) * 6.283185307179586
        self.theta = psi
        self.r = torch.zeros(b, device=dev)
        self.dr = torch.zeros(b, device=dev)
        self.v_ref = torch.zeros(b, device=dev)
        self.lat_ref = torch.zeros(b, device=dev)
        self.latch = torch.zeros(b, device=dev)
        self.psi = torch.zeros(b, device=dev)
        self.psi_i = torch.zeros(b, device=dev)
        self.wz_hist = torch.zeros(b, self.history, device=dev)
        self.ff_hist = torch.zeros(b, self.history, 16, device=dev)
        now = self._gait_obs().unsqueeze(1)
        self.gait_hist = now.repeat(1, self.history, 1)

    def _remap_actor_vx(self, vxs: torch.Tensor) -> torch.Tensor:
        if self.hole_lo < self.cmd_lo:
            in_hole = (vxs > self.hole_lo) & (vxs <= self.cmd_lo)
            v_hole = self.hole_lo + (vxs - self.hole_lo) * self.hole_k + self.hole_boost
            vxs = torch.where(in_hole, v_hole, vxs)
        cap = torch.where(self.v_ref >= self.v_fast_gate,
                          torch.full_like(self.v_ref, self.cap_fast),
                          torch.full_like(self.v_ref, self.cmd_cap)).unsqueeze(1)
        out = torch.where(vxs > self.cmd_lo, torch.minimum(self.cmd_lo + (vxs - self.cmd_lo) * self.cmd_k, cap), vxs)
        return torch.clamp(out, min=self.vx_min)

    def _remap_cpg_vx(self, v: torch.Tensor) -> torch.Tensor:
        if self.hole_lo < self.cmd_lo:
            in_hole = (v > self.hole_lo) & (v <= self.cmd_lo)
            v = torch.where(in_hole, self.hole_lo + (v - self.hole_lo) * self.hole_k + self.hole_boost, v)
        out = torch.where(v > self.cmd_lo, torch.clamp(self.cmd_lo + (v - self.cmd_lo) * self.cpg_cmd_k, max=self.cpg_cmd_cap), v)
        return torch.clamp(out, min=self.vx_min)

    def _ff(self) -> torch.Tensor:
        w = _smoothstep(self.v_ref, self.v_sched_lo, self.v_sched_hi)
        freq_s = self.freq_scale + w * (self.freq_scale_hi - self.freq_scale)
        stroke_f = self.stroke + w * (self.stroke_hi - self.stroke)
        stroke_r = self.stroke + w * (self.hind_stroke_hi - self.stroke)
        clear_f = self.clearance + w * (self.clearance_hi - self.clearance)
        clear_r = self.clearance + w * (self.hind_clearance_hi - self.clearance)
        press_s = self.press + w * (self.press_hi - self.press)
        zdrop_f = self.zdrop + w * (self.zdrop_hi - self.zdrop)
        zdrop_r = self.zdrop + w * (self.hind_zdrop_hi - self.zdrop)
        wlaw_s = self.wheel_law + w * (self.wheel_law_hi - self.wheel_law)

        f, beta, _g, d, on = self._schedule(self.v_ref, freq_s)
        t0 = torch.tensor([0.65, 0.65, 0.87, 0.87], device=self.theta.device).unsqueeze(0)
        c0 = torch.tensor([-1.44, -1.44, -1.37528, -1.37528], device=self.theta.device).unsqueeze(0)
        x0 = -0.25 * torch.sin(t0) - 0.22088 * torch.sin(t0 + c0)
        z0 = -0.25 * torch.cos(t0) - 0.22088 * torch.cos(t0 + c0)

        phi = self.theta / 6.283185307179586
        b_ = beta.unsqueeze(1)
        stance = phi < b_
        s = torch.where(stance, phi / b_, (phi - b_) / (1.0 - b_))
        smooth = s * s * (3.0 - 2.0 * s)
        st_vec = torch.stack((stroke_f, stroke_f, stroke_r, stroke_r), dim=1)
        cl_vec = torch.stack((clear_f, clear_f, clear_r, clear_r), dim=1)
        zd_vec = torch.stack((zdrop_f, zdrop_f, zdrop_r, zdrop_r), dim=1)
        dd = d.unsqueeze(1) * st_vec
        dx = torch.where(stance, dd * (1.0 - 2.0 * s), dd * (2.0 * smooth - 1.0))
        arc = torch.sin(math.pi * s)
        dz = torch.where(stance, -press_s.unsqueeze(1) * arc, cl_vec * arc)
        rr = self.r.unsqueeze(1)
        px = x0 + rr * dx
        pz = z0 + rr * (dz + zd_vec)

        l1 = 0.25
        l2 = 0.22088
        cos_c = (px * px + pz * pz - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
        calf = -torch.acos(torch.clamp(cos_c, -0.999, 0.999))
        calf = torch.clamp(calf, -2.80, -0.86)
        alpha = torch.atan2(l2 * torch.sin(calf), l1 + l2 * torch.cos(calf))
        thigh = torch.atan2(-px, -pz) - alpha

        out = torch.zeros(self.theta.shape[0], 16, device=self.theta.device)
        out[:, torch.tensor([1, 5, 9, 13], device=self.theta.device)] = (thigh - t0) / self.scale + (w * self.thigh_bias_hi / self.scale).unsqueeze(1)
        out[:, torch.tensor([2, 6, 10, 14], device=self.theta.device)] = (calf - c0) / self.scale + (w * self.calf_bias_hi / self.scale).unsqueeze(1)

        v_leg = 2.0 * d * f / beta
        rim = self.v_ref - on * v_leg
        k_ = 0.03 * 1.41421356
        c0_ = 0.5 * (1.0 + torch.erf(phi / k_))
        c1_ = 0.5 * (1.0 + torch.erf((phi - b_) / k_))
        c2_ = 0.5 * (1.0 + torch.erf((phi - 1.0) / k_))
        c = 1.0 - on.unsqueeze(1) * (1.0 - (c0_ * (1.0 - c1_) + c2_))
        run = rim.unsqueeze(1) / 0.086 + c * on.unsqueeze(1) * self.tau_stance / self.wheel_kd
        lead = torch.tensor([self.tau_launch_f, self.tau_launch_f, self.tau_launch_r, self.tau_launch_r],
                            device=self.theta.device).unsqueeze(0) / self.wheel_kd
        g_ = self._gate().unsqueeze(1)
        w_t = g_ * wlaw_s.unsqueeze(1) * run + (1.0 - g_) * (self.v_ref.unsqueeze(1) / 0.086 + lead)
        if self.wheel_bias_hi != 0.0:
            w_t = w_t + g_ * (w * self.wheel_bias_hi).unsqueeze(1)
        out[:, torch.tensor([3, 7, 11, 15], device=self.theta.device)] = w_t / self.wheel_scale

        if self.lat_step > 0.0:
            d_lat = (self.lat_ref * beta / (2.0 * f) * (self.lat_step * self.lat_sign)).clamp(-0.12, 0.12).unsqueeze(1)
            dy = torch.where(stance, d_lat * (1.0 - 2.0 * s), d_lat * (2.0 * smooth - 1.0))
            hip = self.r.unsqueeze(1) * torch.asin(torch.clamp(dy / 0.40, -0.5, 0.5))
            out[:, torch.tensor([0, 4, 8, 12], device=self.theta.device)] = hip / self.hip_scale
        return out

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        if self.theta.shape[0] != b:
            self._init_state(b, obs.device)
        x = obs.clone()
        start = self.action_start
        x[:, start:start + 16 * self.history] -= self.ff_hist.reshape(b, -1)
        h = self.history
        vidx = torch.arange(0, 3 * h, 3, device=obs.device)
        x[:, vidx] = self._remap_actor_vx(obs[:, vidx])

        if self.yaw_k > 0.0:
            gyro = 3 * h + 3 * (h - 1)
            grav = 6 * h + 3 * (h - 1)
            wy = obs[:, gyro + 1] / 0.25
            wz_g = obs[:, gyro + 2] / 0.25
            gy = obs[:, grav + 1]
            gz = obs[:, grav + 2]
            rate = -(wy * gy + wz_g * gz) / (gy * gy + gz * gz).clamp(min=0.25)
            wz_cmd = obs[:, 3 * (h - 1) + 2]
            on_h = (wz_cmd.abs() < 0.02) & (self.v_ref > 0.5)
            self.psi = torch.where(on_h, self.psi + rate * self.dt, torch.zeros_like(self.psi))
            if self.yaw_i > 0.0:
                self.psi_i = torch.where(on_h, torch.clamp(self.psi_i + self.psi * self.dt, -0.6 / self.yaw_i, 0.6 / self.yaw_i),
                                         torch.zeros_like(self.psi))
            wz = torch.where(on_h, torch.clamp(-self.yaw_k * self.psi - self.yaw_i * self.psi_i, -0.6, 0.6), wz_cmd)
            self.wz_hist = torch.cat((self.wz_hist[:, 1:], wz.unsqueeze(1)), dim=1)
            x[:, torch.arange(2, 3 * h, 3, device=obs.device)] = self.wz_hist

        widx = torch.arange(2, 3 * h, 3, device=obs.device)
        yidx = torch.arange(1, 3 * h, 3, device=obs.device)
        x[:, widx] = torch.clamp(x[:, widx], min=-self.wz_max, max=self.wz_max)
        x[:, yidx] = torch.clamp(x[:, yidx], min=-self.vy_max, max=self.vy_max)

        full = torch.cat((x, self.gait_hist.reshape(b, -1)), dim=1)
        ff = self._ff()
        raw = self.actor(full)
        raw_used = raw
        if self.raw_scale_thigh_hi != 1.0 or self.raw_scale_calf_hi != 1.0:
            w = _smoothstep(self.v_ref, self.v_sched_lo, self.v_sched_hi).unsqueeze(1)
            raw_used = raw.clone()
            if self.raw_scale_thigh_hi != 1.0:
                ti = torch.tensor([1, 5, 9, 13], device=obs.device)
                raw_used[:, ti] = raw[:, ti] * (1.0 + w * (self.raw_scale_thigh_hi - 1.0))
            if self.raw_scale_calf_hi != 1.0:
                ci = torch.tensor([2, 6, 10, 14], device=obs.device)
                raw_used[:, ci] = raw[:, ci] * (1.0 + w * (self.raw_scale_calf_hi - 1.0))
        out = raw_used + ff
        if self.hip_adduct > 0.0:
            lo = torch.tensor([-self.hip_adduct, -self.hip_abduct, -self.hip_adduct, -self.hip_abduct], device=obs.device)
            hi = torch.tensor([self.hip_abduct, self.hip_adduct, self.hip_abduct, self.hip_adduct], device=obs.device)
            hips = torch.tensor([0, 4, 8, 12], device=obs.device)
            out[:, hips] = torch.max(torch.min(out[:, hips], hi / self.hip_scale), lo / self.hip_scale)
        if self.kp_thigh_hi > 0.0 or self.kp_calf_hi > 0.0:
            w_kp = _smoothstep(self.v_ref, self.v_kp_lo, self.v_kp_hi).unsqueeze(1)
            q_rel = obs[:, 25 * h - 16:25 * h]
            if self.kp_thigh_hi > 0.0:
                ti = torch.tensor([1, 5, 9, 13], device=obs.device)
                kp_eff = self.kp_dep_thigh + w_kp * (self.kp_thigh_hi - self.kp_dep_thigh)
                g_t = kp_eff / self.kp_dep_thigh
                out[:, ti] = g_t * out[:, ti] - ((kp_eff - self.kp_dep_thigh) / (self.scale * self.kp_dep_thigh)) * q_rel[:, ti]
            if self.kp_calf_hi > 0.0:
                ci = torch.tensor([2, 6, 10, 14], device=obs.device)
                kp_eff = self.kp_dep_calf + w_kp * (self.kp_calf_hi - self.kp_dep_calf)
                g_c = kp_eff / self.kp_dep_calf
                out[:, ci] = g_c * out[:, ci] - ((kp_eff - self.kp_dep_calf) / (self.scale * self.kp_dep_calf)) * q_rel[:, ci]
        self.ff_hist = torch.cat((self.ff_hist[:, 1:], (out - raw).unsqueeze(1)), dim=1)

        v_cmd = self._remap_cpg_vx(obs[:, 3 * (h - 1)])
        on_lat: Optional[torch.Tensor] = None
        if self.lat_step > 0.0:
            vy_cmd = torch.clamp(obs[:, 3 * (h - 1) + 1], min=-self.vy_max, max=self.vy_max)
            step_l = self.accel * self.dt
            self.lat_ref = self.lat_ref + torch.clamp(vy_cmd - self.lat_ref, -step_l, step_l)
            on_lat = torch.clamp((self.lat_ref.abs() - 0.08) / 0.12, 0.0, 1.0)

        if self.accel_launch > 0.0:
            go = (self.v_ref < 0.5) & (v_cmd > 1.5)
            latch = torch.where(go, torch.ones_like(self.latch), self.latch)
            done = (self.v_ref >= self.v_release + self.launch_span) | (self.v_ref >= v_cmd - 0.05) | (v_cmd < 0.5)
            self.latch = torch.where(done, torch.zeros_like(latch), latch)
            rate_v = self.accel + self.latch * (self.accel_launch - self.accel)
        else:
            rate_v = torch.full_like(self.v_ref, self.accel)
        step_v = rate_v * self.dt
        self.v_ref = self.v_ref + torch.max(torch.min(v_cmd.clamp(min=0.0) - self.v_ref, step_v), -step_v)

        w = _smoothstep(self.v_ref, self.v_sched_lo, self.v_sched_hi)
        freq_s = self.freq_scale + w * (self.freq_scale_hi - self.freq_scale)
        _f, _b, g, _d, on = self._schedule(self.v_ref, freq_s)
        on = on * self._gate()
        if on_lat is not None:
            on = torch.max(on, on_lat)
        psi = self._phase_bias(g) * 6.283185307179586
        sub_h = self.dt / 5.0
        a_c = 150.0
        for _i in range(5):
            diff = self.theta.unsqueeze(1) - self.theta.unsqueeze(2)
            bias = psi.unsqueeze(1) - psi.unsqueeze(2)
            coup = self.coupling * torch.sin(diff - bias).sum(dim=2)
            self.theta = self.theta + sub_h * (6.283185307179586 * _f.unsqueeze(1) + coup)
            ddr = a_c * (a_c / 4.0 * (on - self.r) - self.dr)
            self.dr = self.dr + sub_h * ddr
            self.r = self.r + sub_h * self.dr
        self.theta = torch.remainder(self.theta, 6.283185307179586)
        now = self._gait_obs(on_lat).unsqueeze(1)
        self.gait_hist = torch.cat((self.gait_hist[:, 1:], now), dim=1)
        return out


def strip_debug(src: Path, dst: Path) -> None:
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as zo:
        for it in zi.infolist():
            if it.filename.endswith(".debug_pkl"):
                continue
            zo.writestr(it, zi.read(it.filename))


def gait_params(run_dir: Path) -> dict:
    env = yaml.safe_load(open(run_dir / "params" / "env.yaml").read().replace("!!python", "#"))
    g = env["commands"]["gait"]
    keys = (
        "delta", "clearance", "press", "freq_scale", "coupling", "accel", "wheel_kd", "tau_stance",
        "accel_launch", "v_release", "tau_launch_f", "tau_launch_r", "wheel_law",
        "rotary", "yaw_k", "yaw_i", "hip_adduct", "hip_abduct", "zdrop", "stroke",
    )
    out = {k: float(g[k]) for k in keys if k in g}
    out.setdefault("wheel_law", 1.0 if "tau_stance" in g else 0.0)
    return out


def export_variant(ckpt_path: Path, out_dir: Path, overrides: dict, use_f3v8_base: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = ckpt_path.parent
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor, _ = ef.build_stock_actor(ckpt, ef._activation(run_dir))
    actor.eval()
    d = yaml.safe_load(open(run_dir / "params" / "deploy.yaml"))
    history = int(d["history_size"])

    ov = dict(F3V8_BASE) if use_f3v8_base else {}
    ov.update(overrides)

    deploy_wheel_kd = float(ov.pop("deploy_wheel_kd", 0.5))
    deploy_vx_max = float(ov.pop("deploy_vx_max", 7.0))
    deploy_kp_leg = float(ov.pop("deploy_kp_leg", 40.0))
    deploy_kp_hip = float(ov.pop("deploy_kp_hip", -1.0))
    deploy_kp_thigh = float(ov.pop("deploy_kp_thigh", -1.0))
    deploy_kp_calf = float(ov.pop("deploy_kp_calf", -1.0))
    deploy_kd_leg = float(ov.pop("deploy_kd_leg", 1.0))
    deploy_kd_hip = float(ov.pop("deploy_kd_hip", -1.0))
    deploy_kd_thigh = float(ov.pop("deploy_kd_thigh", -1.0))
    deploy_kd_calf = float(ov.pop("deploy_kd_calf", -1.0))

    g = gait_params(run_dir)
    g.update(yaw_k=1.0, yaw_i=0.25, accel_launch=12.0, accel=4.0, v_release=3.2)
    g.update(ov)
    g["kp_dep_thigh"] = deploy_kp_thigh if deploy_kp_thigh > 0 else deploy_kp_leg
    g["kp_dep_calf"] = deploy_kp_calf if deploy_kp_calf > 0 else deploy_kp_leg

    model = T22GaitPolicy(actor, history, **g).eval()
    ts = torch.jit.script(model)
    raw_pt = out_dir / "_raw.pt"
    ts.save(str(raw_pt))
    strip_debug(raw_pt, out_dir / "final.pt")
    raw_pt.unlink()

    d["observations"] = [o for o in d["observations"] if o["name"] != "gait"]
    d["num_one_step_obs"] = ONE_STEP
    d["stateful"] = {"reason": "CPG phase, amplitude, speed reference, launch latch; advances once per call"}
    d["twist_command"]["lin_vel_x"] = [-0.5, deploy_vx_max]
    d["twist_command"]["lin_vel_y"] = [-0.5, 0.5]
    d["twist_command"]["ang_vel_z"] = [-0.5, 0.5]
    for hi in (0, 4, 8, 12):
        d["stiffness"][hi] = deploy_kp_hip if deploy_kp_hip > 0 else deploy_kp_leg
        d["damping"][hi] = deploy_kd_hip if deploy_kd_hip >= 0 else deploy_kd_leg
    for ti in (1, 5, 9, 13):
        d["stiffness"][ti] = deploy_kp_thigh if deploy_kp_thigh > 0 else deploy_kp_leg
        d["damping"][ti] = deploy_kd_thigh if deploy_kd_thigh >= 0 else deploy_kd_leg
    for ci in (2, 6, 10, 14):
        d["stiffness"][ci] = deploy_kp_calf if deploy_kp_calf > 0 else deploy_kp_leg
        d["damping"][ci] = deploy_kd_calf if deploy_kd_calf >= 0 else deploy_kd_leg
    for wi in (3, 7, 11, 15):
        d["damping"][wi] = deploy_wheel_kd
    d["gait"] = g
    yaml.safe_dump(d, open(out_dir / "deploy.yaml", "w"), sort_keys=False)
    shutil.copy(run_dir / "params" / "agent.yaml", out_dir / "agent.yaml")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--ckpt", type=Path, default=WORK / "runs/t18/ck/t18_B3s2/model_499.pt")
    ap.add_argument("--f3v8", action="store_true")
    ap.add_argument("kv", nargs="*")
    a = ap.parse_args()
    ov = {}
    for item in a.kv:
        k, v = item.split("=", 1)
        ov[k] = float(v)
    print(export_variant(a.ckpt, a.out, ov, use_f3v8_base=a.f3v8))


if __name__ == "__main__":
    main()
