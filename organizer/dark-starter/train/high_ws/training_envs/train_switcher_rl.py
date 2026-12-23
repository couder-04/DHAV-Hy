#!/usr/bin/env python3
"""Phase 4 Bounded Residual RL Gait Switcher Trainer.

Trains a compact 36 -> 64 -> 32 -> 3 ELU residual switcher MLP over frozen
Phase 3 experts (General, Stairs, Sprint) and frozen SharedEstimatorFast:
  - Input 36-d summary: [mu(15), z(16), cmd(3), w_cur[1:3](2)]
  - Residual logits clamped to [-rl_logit_bound, +rl_logit_bound] added onto
    Phase 3's velocity-gated manual prior logits (prior_gain * one_hot(base_gait))
  - Unbreakable hard safety shields:
      * Stairs blocked (w_stairs = 0) whenever |v_est| > 2.5
      * Sprint blocked (w_sprint = 0) whenever v_est < 6.0 or rough or braking
  - Slew-limited cross-fade (slew_up=0.10, slew_dn=0.20) + lazy top-2 masking
    (w_k <= 0.02 zeroed), matching runtime_fast.GaitSwitcherFast bit-for-bit.
  - Zero-initialized final layer (rl_W2=0, rl_b2=0) so iteration 0 matches
    Phase 3 manual gating identically.

Checkpoints saved to runs/<run_name>/model_<iter>.pt include:
  - switcher_state_dict: {rl_W0..2, rl_b0..2} directly consumable by export_v2.py --switcher_ckpt
  - actor_state_dict, critic_state_dict, optimizer_state_dict for Stage 4a -> 4b resume/warm-start
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

CODE_DIR = Path(__file__).resolve().parent
V2_DIR = CODE_DIR.parent
REPO_ROOT = V2_DIR.parents[3]

for _p in (V2_DIR, CODE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import estimator as EST  # noqa: E402
import export_v2 as EV2  # noqa: E402
import runtime_fast as RF  # noqa: E402


def _parse_int_tuple(spec: str, min_len: int = 1) -> tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in spec.split(",") if x.strip())
    if len(vals) < min_len or any(v <= 0 for v in vals):
        raise ValueError(f"Expected >= {min_len} positive ints, got {spec!r}")
    return vals


def _strip_arg_flag(argv: list[str], flag: str) -> list[str]:
    out, skip = [], False
    for tok in argv:
        if skip:
            skip = False
            continue
        if tok == flag:
            skip = True
            continue
        if tok.startswith(f"{flag}="):
            continue
        out.append(tok)
    return out


# ---------------------------------------------------------------------------
# 1. Batched GPU Switcher Policy Module (Exact Parity with GaitSwitcherFast)
# ---------------------------------------------------------------------------
class SwitcherPolicyModule(nn.Module):
    """Batched GPU residual RL switcher matching runtime_fast.GaitSwitcherFast exactly.

    MLP: 36 -> 64 -> 32 -> 3 with ELU(alpha=1.0) activations and parameters
    (rl_W0, rl_b0, rl_W1, rl_b1, rl_W2, rl_b2) for direct export via export_v2.py.
    """

    def __init__(
        self,
        num_envs: int = 1,
        device: str | torch.device = "cpu",
        # Manual Sprint thresholds (must match GaitSwitcherFast defaults)
        v_sprint_enter: float = 6.5,
        cmd_sprint_enter: float = 7.5,
        v_sprint_exit: float = 5.8,
        n_up_sprint: float = 1.0,
        brake_cmd_thr: float = 6.0,
        brake_dv_thr: float = 2.0,
        # Manual Stairs thresholds
        v_stairs_max: float = 2.2,
        cmd_stairs_max: float = 3.0,
        stair_pitch_trig: float = 0.15,
        stair_pitch_n: float = 3.0,
        stair_blocked_n: float = 15.0,
        stair_flat_n: float = 50.0,
        # Roughness detector thresholds
        alpha_gy: float = 0.04,
        alpha_r: float = 0.15,
        gy_n: float = 0.08,
        wx_n: float = 0.90,
        r_on: float = 1.0,
        r_emerg: float = 1.8,
        # RL safety shield & residual bounds
        rl_sprint_v_min: float = 6.0,
        rl_stairs_v_max: float = 2.5,
        rl_logit_bound: float = 3.0,
        prior_gain: float = 2.5,
        beta: float = 2.0,
        init_rl_zero: bool = True,
        # Cross-fade & lazy execution
        slew_up: float = 0.10,
        slew_dn: float = 0.20,
        w_eps: float = 0.02,
    ) -> None:
        super().__init__()
        self.v_sprint_enter = float(v_sprint_enter)
        self.cmd_sprint_enter = float(cmd_sprint_enter)
        self.v_sprint_exit = float(v_sprint_exit)
        self.n_up_sprint = float(n_up_sprint)
        self.brake_cmd_thr = float(brake_cmd_thr)
        self.brake_dv_thr = float(brake_dv_thr)

        self.v_stairs_max = float(v_stairs_max)
        self.cmd_stairs_max = float(cmd_stairs_max)
        self.stair_pitch_trig = float(stair_pitch_trig)
        self.stair_pitch_n = float(stair_pitch_n)
        self.stair_blocked_n = float(stair_blocked_n)
        self.stair_flat_n = float(stair_flat_n)

        self.alpha_gy = float(alpha_gy)
        self.alpha_r = float(alpha_r)
        self.gy_n = float(gy_n)
        self.wx_n = float(wx_n)
        self.r_on = float(r_on)
        self.r_emerg = float(r_emerg)

        self.rl_sprint_v_min = float(rl_sprint_v_min)
        self.rl_stairs_v_max = float(rl_stairs_v_max)
        self.rl_logit_bound = float(rl_logit_bound)
        self.prior_gain = float(prior_gain)
        self.beta = float(beta)

        self.slew_up = float(slew_up)
        self.slew_dn = float(slew_dn)
        self.w_eps = float(w_eps)

        # Exact parameter layout matching runtime_fast.GaitSwitcherFast
        self.rl_W0 = nn.Parameter(torch.empty(64, RF.SWITCHER_IN_DIM))
        self.rl_b0 = nn.Parameter(torch.zeros(64))
        self.rl_W1 = nn.Parameter(torch.empty(32, 64))
        self.rl_b1 = nn.Parameter(torch.zeros(32))
        self.rl_W2 = nn.Parameter(torch.empty(3, 32))
        self.rl_b2 = nn.Parameter(torch.zeros(3))

        nn.init.orthogonal_(self.rl_W0, gain=1.0)
        nn.init.orthogonal_(self.rl_W1, gain=1.0)
        if init_rl_zero:
            nn.init.zeros_(self.rl_W2)
        else:
            nn.init.orthogonal_(self.rl_W2, gain=0.1)

        dev = torch.device(device)
        B = max(1, int(num_envs))
        S_init = torch.zeros((B, 12), dtype=torch.float32, device=dev)
        S_init[:, 1] = 1.0
        self.register_buffer("S", S_init, persistent=False)
        w_init = torch.zeros((B, 3), dtype=torch.float32, device=dev)
        w_init[:, 0] = 1.0
        self.register_buffer("w_exec", w_init, persistent=False)
        self.to(dev)

    def _ensure_batch(self, batch_size: int, device: torch.device) -> None:
        if self.S.shape[0] != batch_size or self.S.device != device:
            S_init = torch.zeros((batch_size, 12), dtype=torch.float32, device=device)
            S_init[:, 1] = 1.0
            self.S = S_init
            w_init = torch.zeros((batch_size, 3), dtype=torch.float32, device=device)
            w_init[:, 0] = 1.0
            self.w_exec = w_init

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self.S.zero_()
            self.S[:, 1] = 1.0
            self.w_exec.zero_()
            self.w_exec[:, 0] = 1.0
            return
        if env_ids.dtype == torch.bool:
            if not env_ids.any():
                return
            ids = env_ids.nonzero(as_tuple=False).squeeze(-1)
        else:
            ids = env_ids.to(device=self.S.device, dtype=torch.long)
            if ids.numel() == 0:
                return
        self.S[ids] = 0.0
        self.S[ids, 1] = 1.0
        self.w_exec[ids] = 0.0
        self.w_exec[ids, 0] = 1.0

    def switcher_state_dict(self) -> dict[str, torch.Tensor]:
        """Return clean CPU state_dict directly consumable by export_v2.py --switcher_ckpt."""
        return {
            "rl_W0": self.rl_W0.detach().cpu().clone(),
            "rl_b0": self.rl_b0.detach().cpu().clone(),
            "rl_W1": self.rl_W1.detach().cpu().clone(),
            "rl_b1": self.rl_b1.detach().cpu().clone(),
            "rl_W2": self.rl_W2.detach().cpu().clone(),
            "rl_b2": self.rl_b2.detach().cpu().clone(),
        }

    def forward_mlp(self, sw_in: torch.Tensor) -> torch.Tensor:
        """36 -> 64 -> 32 -> 3 ELU residual logits MLP matching GaitSwitcherFast."""
        h = F.elu(F.linear(sw_in, self.rl_W0, self.rl_b0), 1.0, False)
        h = F.elu(F.linear(h, self.rl_W1, self.rl_b1), 1.0, False)
        return F.linear(h, self.rl_W2, self.rl_b2)

    def build_switcher_input(self, obs360: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """Build 36-d summary [mu(15), z(16), cmd(3), w_cur[1:3](2)]."""
        self._ensure_batch(obs360.shape[0], obs360.device)
        return torch.cat((ctx[:, 0:15], ctx[:, 26:42], obs360[:, 15:18], self.S[:, 2:4]), dim=-1)

    def step_weights(
        self,
        obs360: torch.Tensor,
        ctx: torch.Tensor,
        rl_logits_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance switcher state by 1 step and return (w_exec, w_new, w_old) of shape (B, 3)."""
        B = obs360.shape[0]
        dev = obs360.device
        self._ensure_batch(B, dev)

        S = self.S.clone()
        v_est = ctx[:, 0]
        cmd_vx = obs360[:, 15]
        cmd_vy = obs360[:, 16]
        cmd_wz = obs360[:, 17]
        wx = obs360[:, 33] / 0.25
        gx = obs360[:, 51]
        gy = obs360[:, 52]

        # Prime on first step matching GaitSwitcherFast lines 607-622
        unprimed = S[:, 0] < 0.5
        if unprimed.any():
            S[unprimed] = 0.0
            S[unprimed, 0] = 1.0
            S[unprimed, 1] = 1.0
            S[unprimed, 4] = gy[unprimed]
        primed = ~unprimed
        if primed.any():
            S[primed, 4] = S[primed, 4] + self.alpha_gy * (gy[primed] - S[primed, 4])
        S[:, 11] = S[:, 11] + 1.0

        dgy = gy - S[:, 4]
        r_inst = torch.maximum(dgy.abs() / self.gy_n, wx.abs() / self.wx_n)
        r_ema = S[:, 5] + self.alpha_r * (r_inst - S[:, 5])
        S[:, 5] = r_ema

        is_rough = (r_ema > self.r_on) | (r_inst > self.r_emerg)
        is_brake = (cmd_vx < self.brake_cmd_thr) | ((v_est - cmd_vx) > self.brake_dv_thr)

        # (a) Manual Base Switcher
        can_enter_sprint = (
            (v_est >= self.v_sprint_enter) & (cmd_vx >= self.cmd_sprint_enter) & (~is_rough) & (~is_brake)
        )
        must_exit_sprint = is_rough | is_brake | (v_est < self.v_sprint_exit)
        can_stairs = (v_est.abs() < self.v_stairs_max) & (cmd_vx.abs() < self.cmd_stairs_max)

        pitch_cond = can_stairs & (gx.abs() > self.stair_pitch_trig) & (cmd_vx.abs() > 0.2)
        S[:, 7] = torch.where(pitch_cond, S[:, 7] + 1.0, torch.zeros_like(S[:, 7]))

        blocked_cond = can_stairs & (cmd_vx.abs() > 0.3) & (v_est.abs() < 0.25)
        S[:, 10] = torch.where(blocked_cond, S[:, 10] + 1.0, torch.zeros_like(S[:, 10]))

        flat_cond = (gx.abs() < 0.06) & (gy.abs() < 0.06)
        S[:, 8] = torch.where(flat_cond, S[:, 8] + 1.0, torch.zeros_like(S[:, 8]))

        cur_gait = (S[:, 9] + 0.5).to(torch.long)
        base_gait = torch.zeros(B, dtype=torch.long, device=dev)

        m_sprint = cur_gait == 2
        if m_sprint.any():
            exit_sp = m_sprint & must_exit_sprint
            stay_sp = m_sprint & (~must_exit_sprint)
            base_gait = torch.where(stay_sp, torch.full_like(base_gait, 2), base_gait)
            S[exit_sp, 6] = 0.0

        m_stairs = cur_gait == 1
        if m_stairs.any():
            exit_st = (~can_stairs) | (S[:, 8] >= self.stair_flat_n)
            stay_st = m_stairs & (~exit_st)
            base_gait = torch.where(stay_st, torch.full_like(base_gait, 1), base_gait)

        m_gen = ~(m_sprint | m_stairs)
        if m_gen.any():
            gen_sp = m_gen & can_enter_sprint
            gen_nosp = m_gen & (~can_enter_sprint)
            S[gen_sp, 6] = S[gen_sp, 6] + 1.0
            S[gen_nosp, 6] = 0.0
            enter_sp = gen_sp & (S[:, 6] >= self.n_up_sprint)
            enter_st = gen_nosp & can_stairs & ((S[:, 7] >= self.stair_pitch_n) | (S[:, 10] >= self.stair_blocked_n))
            base_gait = torch.where(enter_sp, torch.full_like(base_gait, 2), base_gait)
            base_gait = torch.where(enter_st, torch.full_like(base_gait, 1), base_gait)

        S[:, 9] = base_gait.to(torch.float32)

        # (b) Bounded Residual RL Logits + Manual Prior + Hard Safety Shield
        sw_in = torch.cat(
            (ctx[:, 0:15], ctx[:, 26:42], cmd_vx.unsqueeze(1), cmd_vy.unsqueeze(1), cmd_wz.unsqueeze(1), S[:, 2:4]),
            dim=-1,
        )
        rl_out = self.forward_mlp(sw_in) if rl_logits_override is None else rl_logits_override[:, :3]
        b = self.rl_logit_bound
        rl_clamped = torch.clamp(rl_out, -b, b)

        prior = F.one_hot(base_gait, num_classes=3).to(dtype=ctx.dtype) * self.prior_gain
        logits = prior + rl_clamped

        stairs_allowed = v_est.abs() <= self.rl_stairs_v_max
        sprint_allowed = (v_est >= self.rl_sprint_v_min) & (~is_rough) & (~is_brake)

        l0 = logits[:, 0]
        l1 = torch.where(stairs_allowed, logits[:, 1], torch.full_like(logits[:, 1], -1e9))
        l2 = torch.where(sprint_allowed, logits[:, 2], torch.full_like(logits[:, 2], -1e9))
        l_masked = torch.stack((l0, l1, l2), dim=1)

        m = l_masked.max(dim=1, keepdim=True).values
        e0 = torch.exp(self.beta * (l0 - m[:, 0]))
        e1 = torch.where(stairs_allowed, torch.exp(self.beta * (l1 - m[:, 0])), torch.zeros_like(e0))
        e2 = torch.where(sprint_allowed, torch.exp(self.beta * (l2 - m[:, 0])), torch.zeros_like(e0))
        es = e0 + e1 + e2
        fb = torch.zeros((B, 3), dtype=ctx.dtype, device=dev)
        fb[:, 0] = 1.0
        w_tgt = torch.where(
            (es <= 1e-9).unsqueeze(1),
            fb,
            torch.stack((e0, e1, e2), dim=1) / es.clamp(min=1e-9).unsqueeze(1),
        )

        # (c) Slew-limited smooth cross-fade
        w_old = S[:, 1:4].clone()
        d = w_tgt - w_old
        slew_lim = torch.where(d >= 0.0, self.slew_up, self.slew_dn)
        w_new = torch.clamp(w_old + torch.clamp(d, -slew_lim, slew_lim), 0.0, 1.0)

        # Hard safety cap on weights when disallowed and inactive
        w2_zero = (v_est < self.rl_sprint_v_min) & (w_old[:, 2] <= 1e-6)
        w1_zero = (v_est.abs() > self.rl_stairs_v_max) & (w_old[:, 1] <= 1e-6)
        w_new = torch.stack(
            (
                w_new[:, 0],
                torch.where(w1_zero, torch.zeros_like(w_new[:, 1]), w_new[:, 1]),
                torch.where(w2_zero, torch.zeros_like(w_new[:, 2]), w_new[:, 2]),
            ),
            dim=1,
        )

        ws = w_new.sum(dim=1, keepdim=True)
        w_new = torch.where(ws <= 1e-9, fb, w_new / ws.clamp(min=1e-9))

        # (d) Lazy execution mask: zero <= w_eps, enforce <= 2 active nets, renormalize
        we = torch.where(w_new > self.w_eps, w_new, torch.zeros_like(w_new))
        all3 = (we[:, 0] > 0.0) & (we[:, 1] > 0.0) & (we[:, 2] > 0.0)
        if all3.any():
            drop0 = all3 & (we[:, 0] <= we[:, 1]) & (we[:, 0] <= we[:, 2])
            drop1 = all3 & (~drop0) & (we[:, 1] <= we[:, 2])
            drop2 = all3 & (~drop0) & (~drop1)
            we = torch.stack(
                (
                    torch.where(drop0, torch.zeros_like(we[:, 0]), we[:, 0]),
                    torch.where(drop1, torch.zeros_like(we[:, 1]), we[:, 1]),
                    torch.where(drop2, torch.zeros_like(we[:, 2]), we[:, 2]),
                ),
                dim=1,
            )

        wes = we.sum(dim=1, keepdim=True)
        w_exec = torch.where(wes <= 1e-9, fb, we / wes.clamp(min=1e-9))

        S[:, 1:4] = w_new.detach()
        self.S = S.detach()
        self.w_exec = w_exec.detach()
        return w_exec, w_new, w_old

    def forward(self, obs360: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        w_exec, _, _ = self.step_weights(obs360, ctx)
        return w_exec


# ---------------------------------------------------------------------------
# 2. Batched Frozen Expert Wrappers & Phase 3 Ensemble Loader
# ---------------------------------------------------------------------------
class BatchedStairsExpert(nn.Module):
    """Batched GPU wrapper around extracted TorchScript stair policy (or generic expert)."""

    def __init__(self, stair_mod: nn.Module) -> None:
        super().__init__()
        inner_mod = getattr(stair_mod, "net", stair_mod)
        self.has_stair_state = all(hasattr(inner_mod, k) for k in ("inner", "leg", "g", "r"))
        if self.has_stair_state:
            self.inner = inner_mod.inner.eval()
            for p in self.inner.parameters():
                p.requires_grad_(False)
            self.register_buffer("leg", inner_mod.leg.detach().clone())
            self.register_buffer("g", inner_mod.g.detach().clone())
            self.register_buffer("r", inner_mod.r.detach().clone())
            self.generic = None
        else:
            self.generic = stair_mod.eval()
            for p in self.generic.parameters():
                p.requires_grad_(False)

        self.cmd_hist: torch.Tensor | None = None
        self.act_hist: torch.Tensor | None = None
        self.primed: torch.Tensor | None = None

    def _ensure_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> None:
        if not self.has_stair_state:
            return
        if self.cmd_hist is None or self.cmd_hist.shape[0] != batch_size or self.cmd_hist.device != device:
            self.cmd_hist = torch.zeros((batch_size, 6, 3), dtype=dtype, device=device)
            self.act_hist = torch.zeros((batch_size, 6, 16), dtype=dtype, device=device)
            self.primed = torch.zeros((batch_size,), dtype=torch.bool, device=device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if self.has_stair_state and self.primed is not None:
            if env_ids is None:
                self.cmd_hist.zero_()
                self.act_hist.zero_()
                self.primed.zero_()
            else:
                ids = env_ids.nonzero(as_tuple=False).squeeze(-1) if env_ids.dtype == torch.bool else env_ids
                if ids.numel() > 0:
                    self.cmd_hist[ids] = 0.0
                    self.act_hist[ids] = 0.0
                    self.primed[ids] = False
        elif self.generic is not None and hasattr(self.generic, "reset") and env_ids is None:
            self.generic.reset()

    @torch.no_grad()
    def forward_active(self, obs360: torch.Tensor, ctx: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
        B = obs360.shape[0]
        dev = obs360.device
        out = torch.zeros((B, 16), dtype=obs360.dtype, device=dev)
        if not active_mask.any():
            return out
        if not self.has_stair_state:
            idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
            out[idx] = self.generic(obs360[idx], ctx[idx])
            return out

        self._ensure_state(B, dev, obs360.dtype)
        idx = active_mask.nonzero(as_tuple=False).squeeze(-1)
        obs_a = obs360[idx]
        cmd_a = obs_a[:, 15:18]

        pr = self.primed[idx]
        ch = self.cmd_hist[idx]
        if (~pr).any():
            ch[~pr] = cmd_a[~pr].unsqueeze(1).expand(-1, 6, -1)
            self.primed[idx[~pr]] = True
        if pr.any():
            ch[pr] = torch.cat((ch[pr, 1:, :], cmd_a[pr].unsqueeze(1)), dim=1)
        self.cmd_hist[idx] = ch

        x = obs_a.clone()
        x[:, 0:18] = ch.reshape(-1, 18)
        ah = self.act_hist[idx]
        x[:, 246:342] = ah.reshape(-1, 96)

        a = self.inner(x)
        ah_new = torch.cat((ah[:, 1:, :], a.unsqueeze(1)), dim=1)
        self.act_hist[idx] = ah_new

        dq = x[:, 150:246].reshape(-1, 6, 16)[:, 5] / 0.05
        vt = torch.clamp(a * 5.0, -45.0, 45.0)
        a_leg = a - self.g.unsqueeze(0) * dq
        a_wh = (dq + self.r.unsqueeze(0) * (vt - dq)) / 5.0
        out[idx] = torch.where(self.leg.unsqueeze(0), a_leg, a_wh)
        return out

    def forward(self, obs360: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        mask = torch.ones(obs360.shape[0], dtype=torch.bool, device=obs360.device)
        return self.forward_active(obs360, ctx, mask)


def _estimator_from_fast_sd(fast_sd: dict[str, torch.Tensor]) -> EST.MultiScaleEstimator:
    est = EST.MultiScaleEstimator(hist_len=RF.HIST_LEN, hidden_ch=48, latent_dim=RF.LATENT_DIM)
    mapped: dict[str, torch.Tensor] = {}
    skip = {"alphas", "one_minus_alphas", "ring_feat", "ema", "S", "last_mu", "last_sigma", "last_ctx"}
    for k, v in fast_sd.items():
        if k in skip:
            continue
        nk = k.replace("head_log_unc.", "head_log_std.")
        mapped[nk] = v
    est.load_state_dict(mapped, strict=True)
    return est


class FrozenPhase3Ensemble(nn.Module):
    """Frozen Phase 3 estimator + 3 experts (General, Stairs, Sprint) for batched GPU rollouts."""

    def __init__(
        self,
        estimator: EST.MultiScaleEstimator,
        general: nn.Module,
        stairs: BatchedStairsExpert,
        sprint: nn.Module,
    ) -> None:
        super().__init__()
        self.estimator = estimator.eval()
        self.general = general.eval()
        self.stairs = stairs.eval()
        self.sprint = sprint.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @classmethod
    def from_phase3_pt(cls, phase3_pt: Path) -> "FrozenPhase3Ensemble":
        if not phase3_pt.is_file():
            raise FileNotFoundError(f"Phase 3 TorchScript not found: {phase3_pt}")
        ts = torch.jit.load(str(phase3_pt), map_location="cpu").eval()
        est = _estimator_from_fast_sd(ts.estimator.state_dict())
        stairs = BatchedStairsExpert(ts.stairs)
        return cls(estimator=est, general=ts.general, stairs=stairs, sprint=ts.sprint)

    @classmethod
    def from_components(
        cls,
        gen_ckpt: Path,
        sprint_ckpt: Path,
        sprint_base_pt: Path,
        stairs_from: Path,
    ) -> "FrozenPhase3Ensemble":
        gen_asd, _ = EV2._extract_actor_sd(gen_ckpt)
        sprint_asd, _ = EV2._extract_actor_sd(sprint_ckpt)
        est_fast = EV2.load_estimator_from_sd(gen_asd)
        est = _estimator_from_fast_sd(est_fast.state_dict())
        general = EV2.load_film_expert_from_sd(gen_asd)
        sprint = EV2.load_residual_sprint_from_sd(sprint_asd, sprint_base_pt)
        stairs_ad, _ = EV2.extract_stairs_adapter(stairs_from)
        stairs = BatchedStairsExpert(stairs_ad)
        return cls(estimator=est, general=general, stairs=stairs, sprint=sprint)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        self.stairs.reset(env_ids)

    @torch.no_grad()
    def compute_ctx(self, obs_dict: Any) -> torch.Tensor:
        x_a = obs_dict["actor"]
        if "est_hist" not in obs_dict:
            return torch.zeros((x_a.shape[0], EST.CTX_DIM), dtype=x_a.dtype, device=x_a.device)
        hist = EST.unpack_est_hist(obs_dict["est_hist"], EST.HIST_LEN)
        ema = obs_dict["est_ema"] if "est_ema" in obs_dict else EST.fallback_ema_from_hist(hist)
        cal = (
            obs_dict["est_cal"]
            if "est_cal" in obs_dict
            else torch.zeros((x_a.shape[0], EST.CAL_DIM), dtype=x_a.dtype, device=x_a.device)
        )
        mu_raw, log_std, z_lat = self.estimator(hist, ema)
        return EST.format_ctx(mu_raw, log_std, z_lat, cal)

    @torch.no_grad()
    def compute_expert_actions(self, obs360: torch.Tensor, ctx: torch.Tensor, w_exec: torch.Tensor) -> torch.Tensor:
        B = obs360.shape[0]
        dev = obs360.device
        out = torch.zeros((B, 16), dtype=obs360.dtype, device=dev)

        m0 = w_exec[:, 0] > 0.02
        if m0.any():
            if m0.all():
                out = out + w_exec[:, 0:1] * self.general(obs360, ctx)
            else:
                idx = m0.nonzero(as_tuple=False).squeeze(-1)
                out[idx] = out[idx] + w_exec[idx, 0:1] * self.general(obs360[idx], ctx[idx])

        m1 = w_exec[:, 1] > 0.02
        if m1.any():
            a1 = self.stairs.forward_active(obs360, ctx, m1)
            out = out + w_exec[:, 1:2] * a1

        m2 = w_exec[:, 2] > 0.02
        if m2.any():
            if m2.all():
                out = out + w_exec[:, 2:3] * self.sprint(obs360, ctx)
            else:
                idx = m2.nonzero(as_tuple=False).squeeze(-1)
                out[idx] = out[idx] + w_exec[idx, 2:3] * self.sprint(obs360[idx], ctx[idx])

        return out


# ---------------------------------------------------------------------------
# 3. rsl_rl Actor Wrapper (Exposes rl_W0..2, rl_b0..2 & GaussianDistribution)
# ---------------------------------------------------------------------------
def build_switcher_actor_class():
    """Return SwitcherActor subclassing rsl_rl.models.MLPModel with SwitcherPolicyModule."""
    from rsl_rl.models import MLPModel

    class SwitcherActor(MLPModel):
        """Trainable 36 -> 64 -> 32 -> 3 switcher actor with zero-init final layer."""

        def __init__(
            self,
            obs,
            obs_groups: dict[str, list[str]],
            obs_set: str,
            output_dim: int = 3,
            switcher_module: SwitcherPolicyModule | None = None,
            distribution_cfg: dict | None = None,
            **kwargs,
        ) -> None:
            kwargs.pop("hidden_dims", None)
            kwargs.pop("activation", None)
            kwargs.pop("obs_normalization", None)
            super().__init__(
                obs=obs,
                obs_groups=obs_groups,
                obs_set=obs_set,
                output_dim=output_dim,
                hidden_dims=(64, 32),
                activation="elu",
                obs_normalization=False,
                distribution_cfg=distribution_cfg,
            )
            if hasattr(self, "mlp"):
                del self.mlp
            self.switcher = switcher_module if switcher_module is not None else SwitcherPolicyModule(init_rl_zero=True)

        def forward(self, obs, masks=None, hidden_state=None, stochastic_output: bool = False):
            del hidden_state
            if masks is not None and not self.is_recurrent:
                from rsl_rl.utils import unpad_trajectories

                obs = unpad_trajectories(obs, masks)
            sw_in = self.get_latent(obs)
            mean_logits = self.switcher.forward_mlp(sw_in)
            if self.distribution is not None:
                if stochastic_output:
                    self.distribution.update(mean_logits)
                    return self.distribution.sample()
                return self.distribution.deterministic_output(mean_logits)
            return mean_logits

    return SwitcherActor


# ---------------------------------------------------------------------------
# 4. Privileged Terrain Roughness Critic Observation
# ---------------------------------------------------------------------------
def terrain_roughness_obs(env) -> torch.Tensor:
    """Compute 4-d terrain roughness summary [h_std, h_span, slope_x, miss_frac] from terrain_scan."""
    B = env.num_envs
    dev = env.device
    sensors = getattr(env.scene, "sensors", None)
    if sensors is None or "terrain_scan" not in sensors:
        return torch.zeros((B, 4), dtype=torch.float32, device=dev)
    d = env.scene["terrain_scan"].data
    hit = d.distances >= 0.0
    n_hit = hit.sum(dim=1)
    h_rel = d.hit_pos_w[:, :, 2] - d.pos_w[:, 2:3]
    h_masked = torch.where(hit, h_rel, torch.zeros_like(h_rel))
    h_mean = h_masked.sum(dim=1) / n_hit.clamp(min=1).float()
    diff = torch.where(hit, h_rel - h_mean.unsqueeze(1), torch.zeros_like(h_rel))
    h_var = diff.pow(2).sum(dim=1) / n_hit.clamp(min=1).float()
    h_std = torch.sqrt(h_var.clamp(min=0.0))

    h_for_max = torch.where(hit, h_rel, torch.full_like(h_rel, -1e4))
    h_for_min = torch.where(hit, h_rel, torch.full_like(h_rel, 1e4))
    h_span = torch.where(n_hit > 0, h_for_max.max(dim=1).values - h_for_min.min(dim=1).values, torch.zeros_like(h_std))

    dx = d.hit_pos_w[:, :, 0] - d.pos_w[:, 0:1]
    dx_m = torch.where(hit, dx, torch.zeros_like(dx))
    dx_mean = dx_m.sum(dim=1) / n_hit.clamp(min=1).float()
    dx_c = torch.where(hit, dx - dx_mean.unsqueeze(1), torch.zeros_like(dx))
    denom = dx_c.pow(2).sum(dim=1).clamp(min=1e-4)
    slope_x = (dx_c * diff).sum(dim=1) / denom
    miss_frac = 1.0 - hit.float().mean(dim=1)

    return torch.clamp(torch.stack((h_std, h_span, slope_x, miss_frac), dim=1), -10.0, 10.0)


# ---------------------------------------------------------------------------
# 5. CLI & MJLab Training Entrypoint
# ---------------------------------------------------------------------------
def _build_switcher_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--phase3_pt", type=str, default="", help="Frozen Phase 3 UnifiedFastPolicy TorchScript")
    ap.add_argument("--gen_ckpt", type=str, default="", help="Phase 1 General checkpoint (if --phase3_pt omitted)")
    ap.add_argument("--sprint_ckpt", type=str, default="", help="Phase 2 Sprint checkpoint (if --phase3_pt omitted)")
    ap.add_argument("--sprint_base_pt", type=str, default=str(EV2.DEFAULT_SPRINT_BASE_PT))
    ap.add_argument("--stairs_from", type=str, default=str(EV2.DEFAULT_STAIRS_FROM))
    ap.add_argument("--warm_start", type=str, default="", help="Switcher checkpoint for Stage 4a -> 4b resume")
    ap.add_argument("--resume_opt", action="store_true", help="Also restore optimizer state on --warm_start")
    ap.add_argument("--sw_std", type=float, default=0.60, help="Initial/clamped PPO Gaussian std on residual logits")
    ap.add_argument("--fall_penalty", type=float, default=-8.0, help="Signed reward added on fall termination")
    ap.add_argument("--smooth_w", type=float, default=0.15, help="Penalty weight on ||w_new - w_old||_1 jitter")
    ap.add_argument("--speed_w", type=float, default=0.50, help="Forward speed progress weight toward cmd_vx")
    ap.add_argument("--track_w", type=float, default=1.50, help="Velocity tracking reward weight")
    ap.add_argument("--tilt_w", type=float, default=0.50, help="Body tilt penalty weight")
    ap.add_argument("--sc_w", type=float, default=0.50, help="Self-collision contact penalty weight")
    ap.add_argument("--critic_hidden", type=str, default="256,128,64")
    return ap


def _load_ensemble_from_args(sw_args: argparse.Namespace) -> FrozenPhase3Ensemble:
    p3 = str(sw_args.phase3_pt).strip()
    if p3:
        return FrozenPhase3Ensemble.from_phase3_pt(Path(p3))
    gen_p = str(sw_args.gen_ckpt).strip()
    sp_p = str(sw_args.sprint_ckpt).strip()
    if not gen_p or not sp_p:
        raise SystemExit("[ERROR] Provide either --phase3_pt OR both --gen_ckpt and --sprint_ckpt")
    return FrozenPhase3Ensemble.from_components(
        gen_ckpt=Path(gen_p),
        sprint_ckpt=Path(sp_p),
        sprint_base_pt=Path(str(sw_args.sprint_base_pt).strip()),
        stairs_from=Path(str(sw_args.stairs_from).strip()),
    )


def main() -> None:
    sw_ap = _build_switcher_arg_parser()
    SW, REST = sw_ap.parse_known_args()
    # Prevent train_smooth9 from trying to load a 360-d checkpoint or running mlp symmetry loss
    REST = _strip_arg_flag(REST, "--sym_loss") + ["--sym_loss", "0.0"]
    REST = _strip_arg_flag(REST, "--warm_start") + ["--warm_start", ""]
    sys.argv = [sys.argv[0]] + REST

    ensemble_cpu = _load_ensemble_from_args(SW)

    import train_sf as TSF  # noqa: E402

    TSF.SF.unified = False
    critic_hidden = _parse_int_tuple(SW.critic_hidden, min_len=2)
    orig_sf_patch = TSF.patched_run_train

    def patched_switcher_train(orig):
        def after_sf(task_id, cfg, log_dir):
            import mjlab.scripts.train as MT
            from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
            from mjlab.rl import RslRlVecEnvWrapper
            from rsl_rl.algorithms import PPO
            from tensordict import TensorDict

            env_cfg = cfg.env
            actor_terms = env_cfg.observations["actor"].terms
            est_terms = {
                k: copy.deepcopy(actor_terms[k])
                for k in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions")
            }
            env_cfg.observations["est_hist"] = ObservationGroupCfg(
                terms=est_terms,
                concatenate_terms=True,
                enable_corruption=True,
                history_length=EST.HIST_LEN,
            )
            env_cfg.observations["est_ema"] = ObservationGroupCfg(
                terms={"ema_proprio": ObservationTermCfg(func=TSF.CDR.build_est_ema_obs, clip=(-100.0, 100.0))},
                concatenate_terms=True,
                enable_corruption=False,
            )
            env_cfg.observations["est_cal"] = ObservationGroupCfg(
                terms={"cal_state": ObservationTermCfg(func=TSF.CDR.build_est_cal_obs, clip=(-100.0, 100.0))},
                concatenate_terms=True,
                enable_corruption=False,
            )
            if TSF.SF.priv_critic and "critic" in env_cfg.observations:
                env_cfg.observations["critic"].terms["sw_terrain_roughness"] = ObservationTermCfg(
                    func=terrain_roughness_obs,
                    clip=(-10.0, 10.0),
                )

            TSF.RT10.add_nan_guard(env_cfg)

            # Configure PPO agent for 3-d switcher logits over 36-d sw_in
            cfg.agent.obs_groups = {"actor": ["sw_in"], "critic": ["critic", "sw_critic_extra"]}
            cfg.agent.actor.hidden_dims = (64, 32)
            cfg.agent.actor.activation = "elu"
            cfg.agent.actor.obs_normalization = False
            if cfg.agent.actor.distribution_cfg is None:
                cfg.agent.actor.distribution_cfg = {
                    "class_name": "GaussianDistribution",
                    "init_std": float(SW.sw_std),
                    "std_type": "scalar",
                    "std_range": (1e-4, 2.0),
                }
            else:
                cfg.agent.actor.distribution_cfg["init_std"] = float(SW.sw_std)
            cfg.agent.critic.hidden_dims = critic_hidden
            cfg.agent.critic.obs_normalization = True
            cfg.agent.algorithm.symmetry_cfg = None
            cfg.agent.clip_actions = None

            class SwitcherVecEnv(RslRlVecEnvWrapper):
                """Wraps MJLab env as a 3-logit gait-switcher environment over frozen Phase 3 experts."""

                def __init__(self, env, clip_actions=None):
                    super().__init__(env, clip_actions=None)
                    self.num_actions = 3
                    dev = self.device
                    self.ensemble = copy.deepcopy(ensemble_cpu).to(dev).eval()
                    for p in self.ensemble.parameters():
                        p.requires_grad_(False)
                    self.switcher = SwitcherPolicyModule(num_envs=self.num_envs, device=dev, init_rl_zero=True)
                    self.fall_penalty = float(SW.fall_penalty)
                    self.smooth_w = float(SW.smooth_w)
                    self.speed_w = float(SW.speed_w)
                    self.track_w = float(SW.track_w)
                    self.tilt_w = float(SW.tilt_w)
                    self.sc_w = float(SW.sc_w)

                    self._last_obs360 = torch.zeros((self.num_envs, 360), dtype=torch.float32, device=dev)
                    self._last_ctx = torch.zeros((self.num_envs, EST.CTX_DIM), dtype=torch.float32, device=dev)
                    obs0 = super().get_observations()
                    self._augment(obs0)

                def _augment(self, obs: TensorDict) -> TensorDict:
                    x_a = obs["actor"]
                    ctx = self.ensemble.compute_ctx(obs)
                    self._last_obs360 = x_a.detach()
                    self._last_ctx = ctx.detach()
                    sw_in = self.switcher.build_switcher_input(x_a, ctx)
                    obs["sw_in"] = sw_in
                    obs["sw_critic_extra"] = torch.cat(
                        (sw_in, self.switcher.S[:, 1:4], ctx[:, 15:26], ctx[:, 42:46]), dim=-1
                    )
                    return obs

                def get_observations(self) -> TensorDict:
                    return self._augment(super().get_observations())

                def reset(self):
                    obs, extras = super().reset()
                    self.switcher.reset()
                    self.ensemble.reset()
                    return self._augment(obs), extras

                def step(self, actions: torch.Tensor):
                    rl_logits = actions[:, :3]
                    with torch.no_grad():
                        w_exec, w_new, w_old = self.switcher.step_weights(
                            self._last_obs360, self._last_ctx, rl_logits_override=rl_logits
                        )
                        a_robot = self.ensemble.compute_expert_actions(self._last_obs360, self._last_ctx, w_exec)

                    obs_dict, _rew, terminated, truncated, extras = self.env.step(a_robot)
                    obs = TensorDict(obs_dict, batch_size=[self.num_envs])
                    dones = terminated | truncated

                    u = self.unwrapped
                    rob = u.scene["robot"].data
                    v = rob.root_link_lin_vel_b
                    wv = rob.root_link_ang_vel_b
                    g = rob.projected_gravity_b
                    cmd = u.command_manager.get_command("twist")
                    cx, cy, cz = cmd[:, 0], cmd[:, 1], cmd[:, 2]

                    r_track = self.track_w * (
                        torch.exp(-(v[:, 0] - cx).abs() / (0.5 + 0.1 * cx.abs()))
                        - 0.2 * (v[:, 1] - cy).abs()
                        - 0.1 * (wv[:, 2] - cz).abs()
                    )
                    r_speed = (
                        self.speed_w
                        * (torch.minimum(v[:, 0].clamp(min=0.0), cx.clamp(min=0.0)) / 10.0)
                        * (cx > 0.5).float()
                    )
                    r_tilt = -self.tilt_w * (g[:, 0] ** 2 + g[:, 1] ** 2)
                    if "self_collision" in getattr(u.scene, "sensors", {}):
                        fh = u.scene["self_collision"].data.force_history
                        sc = (torch.norm(fh, dim=-1) > 1.0).flatten(1).any(dim=1).float()
                    else:
                        sc = torch.zeros_like(cx)
                    r_sc = -self.sc_w * sc
                    dw_l1 = (w_new - w_old).abs().sum(dim=1)
                    r_smooth = -self.smooth_w * dw_l1
                    fall = terminated & ~truncated
                    r_fall = self.fall_penalty * fall.float()

                    rew = torch.nan_to_num(
                        r_track + r_speed + r_tilt + r_sc + r_smooth + r_fall,
                        nan=0.0,
                        posinf=0.0,
                        neginf=self.fall_penalty,
                    )

                    if dones.any():
                        self.switcher.reset(dones)
                        self.ensemble.reset(dones)

                    lg = extras.setdefault("log", {})
                    lg["Switcher/w_general"] = float(w_exec[:, 0].mean())
                    lg["Switcher/w_stairs"] = float(w_exec[:, 1].mean())
                    lg["Switcher/w_sprint"] = float(w_exec[:, 2].mean())
                    lg["Switcher/dw_l1"] = float(dw_l1.mean())
                    lg["Switcher/r_track"] = float(r_track.mean())
                    lg["Switcher/r_speed"] = float(r_speed.mean())
                    lg["Switcher/fall_rate"] = float(fall.float().mean())
                    lg["Switcher/vx"] = float(v[:, 0].mean())
                    lg["Switcher/cx"] = float(cx.mean())
                    hi = cx > 8.0
                    if hi.any():
                        lg["Switcher/vx_at_cmd_hi"] = float(v[hi, 0].mean())

                    if not self.cfg.is_finite_horizon:
                        extras["time_outs"] = truncated
                    return self._augment(obs), rew, dones.to(dtype=torch.long), extras

            MT.RslRlVecEnvWrapper = SwitcherVecEnv

            SwitcherActor = build_switcher_actor_class()
            orig_construct = PPO.construct_algorithm

            def construct_switcher_ppo(obs, env, acfg, device):
                actor_cfg = copy.deepcopy(acfg["actor"])
                alg = orig_construct(obs, env, acfg, device)
                sw_actor = SwitcherActor(
                    obs=obs,
                    obs_groups=acfg["obs_groups"],
                    obs_set="actor",
                    output_dim=3,
                    distribution_cfg=actor_cfg.get("distribution_cfg"),
                ).to(device)
                alg.actor = sw_actor
                alg._raw_actor = sw_actor
                ppo_params = list(alg.actor.parameters()) + list(alg.critic.parameters())
                alg.optimizer = torch.optim.Adam(ppo_params, lr=alg.learning_rate)
                return alg

            PPO.construct_algorithm = staticmethod(construct_switcher_ppo)

            syms = TSF.TU._resolve_teacher_symbols()
            Runner = syms["runner_cls"]
            orig_save = Runner.save

            def save_switcher(self, path: str, infos=None) -> None:
                orig_save(self, path, infos)
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                sw_sd = self.alg._raw_actor.switcher.switcher_state_dict()
                ckpt["switcher_state_dict"] = sw_sd
                ckpt.update(sw_sd)
                ckpt["sw_args"] = vars(SW)
                torch.save(ckpt, path)

            Runner.save = save_switcher

            def warm_start_switcher(self, path: str) -> None:
                if not path:
                    return
                if not os.path.isfile(path):
                    raise SystemExit(f"[ERROR] --warm_start checkpoint not found: {path}")
                ck = torch.load(path, map_location="cpu", weights_only=False)
                if "actor_state_dict" in ck:
                    self.alg._raw_actor.load_state_dict(ck["actor_state_dict"], strict=True)
                else:
                    EV2.load_switcher_weights(self.alg._raw_actor.switcher, Path(path))
                csd = ck.get("critic_state_dict")
                if csd is not None:
                    cur_sd = self.alg._raw_critic.state_dict()
                    if (
                        "mlp.0.weight" in csd
                        and "mlp.0.weight" in cur_sd
                        and csd["mlp.0.weight"].shape == cur_sd["mlp.0.weight"].shape
                    ):
                        self.alg._raw_critic.load_state_dict(csd, strict=True)
                        print("[switcher] warm_start: loaded actor + critic strictly", flush=True)
                    elif (
                        "mlp.0.weight" in csd
                        and "mlp.0.weight" in cur_sd
                        and csd["mlp.0.weight"].shape[0] == cur_sd["mlp.0.weight"].shape[0]
                        and csd["mlp.0.weight"].shape[1] < cur_sd["mlp.0.weight"].shape[1]
                    ):
                        old_in = int(csd["mlp.0.weight"].shape[1])
                        new_sd = dict(cur_sd)
                        new_w = torch.zeros_like(cur_sd["mlp.0.weight"])
                        new_w[:, :old_in].copy_(csd["mlp.0.weight"].to(device=new_w.device, dtype=new_w.dtype))
                        new_sd["mlp.0.weight"] = new_w
                        for k, v in csd.items():
                            if k != "mlp.0.weight" and k in new_sd and new_sd[k].shape == v.shape:
                                new_sd[k] = v.to(device=new_sd[k].device, dtype=new_sd[k].dtype)
                        self.alg._raw_critic.load_state_dict(new_sd, strict=True)
                        print(
                            f"[switcher] warm_start: extended critic {old_in} -> {int(cur_sd['mlp.0.weight'].shape[1])}",
                            flush=True,
                        )
                if SW.resume_opt and "optimizer_state_dict" in ck:
                    try:
                        self.alg.optimizer.load_state_dict(ck["optimizer_state_dict"])
                        print("[switcher] warm_start: restored optimizer_state_dict", flush=True)
                    except ValueError as e:
                        print(f"[switcher] warm_start: skipped optimizer restore ({e})", flush=True)
                self.current_learning_iteration = 0
                uenv = getattr(self.env, "unwrapped", self.env)
                if hasattr(uenv, "common_step_counter"):
                    uenv.common_step_counter = 0

            Runner.warm_start = warm_start_switcher

            if str(SW.warm_start).strip():
                orig_runner_init = Runner.__init__

                def init_with_sw_ws(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
                    orig_runner_init(self, env, train_cfg, log_dir=log_dir, device=device, **kwargs)
                    self.warm_start(str(SW.warm_start).strip())

                Runner.__init__ = init_with_sw_ws

            print(
                f"[switcher] Phase 4 RL Switcher ON: fall_penalty={float(SW.fall_penalty):g}, "
                f"smooth_w={float(SW.smooth_w):g}, speed_w={float(SW.speed_w):g}, track_w={float(SW.track_w):g}",
                flush=True,
            )
            return orig(task_id, cfg, log_dir)

        return orig_sf_patch(after_sf)

    TSF.patched_run_train = patched_switcher_train
    TSF.main()


if __name__ == "__main__":
    main()
