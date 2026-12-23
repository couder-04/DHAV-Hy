#!/usr/bin/env python3
"""Step C: Clean-Slate Delay-Adaptive Bounded RL Gait Switcher (V3_SWITCH_RL).

Trains a tiny 45 -> 64 -> 32 -> 1 ELU MLP switcher (``obs_normalization=True``,
zero-init final layer, 0 ``std`` tensors in exported weights) over frozen
TorchScript experts ``V3_MID_BRAKE`` and ``V3_HIGH_BRAKE`` using the exact
deployed ``V2_VEST`` speed estimator (``warm_v3/vest_v2.pt``).

Compact 45-d actor input:
  [vh_est(1), cmd(3), proj_grav_xy(2), base_ang_vel(3), r_lat_ema(1),
   w_prev(1), dw_prev(1), wheel_vel_mean(1), high_tcn_z(32)]

Output & safety shield:
  - Predicts bounded ``delta_dw`` added to a velocity-gated base prior:
      * +0.04 when vh_est >= 4.2 & cmd_vx >= 6.5 & r_lat_ema < 0.95
      * -0.06 when cmd_vx < 6.0 or vh_est < 3.9 or r_lat_ema > 1.2
  - Clamped to |dw| <= 0.05/step (>= 0.40 s smooth cross-fade at 50 Hz).
  - Hard safety shield: w_tgt = 0 (dw = -0.05) whenever vh_est < 3.3 or cmd_vx < 6.0.
  - Action blend: a = (1.0 - w) * a_mid + w * a_high with per-branch 6-frame
    ``last_action`` histories maintained cleanly.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from tensordict import TensorDict

CODE_DIR = Path(__file__).resolve().parent
V2_DIR = CODE_DIR.parent

for _p in (V2_DIR, CODE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Wheel joint velocity indices in 360-d term-major obs (newest frame: 230..245, wheels at +3,+7,+11,+15)
WHEEL_VEL_IDX = (233, 237, 241, 245)
SLEW_MAX = 0.05
DELTA_CLIP_DEFAULT = 0.08
SWITCH_IN_DIM = 45

SWITCH_FEATURE_NAMES = (
    "vh_est",
    "cmd_vx",
    "cmd_vy",
    "cmd_wz",
    "gx",
    "gy",
    "wx",
    "wy",
    "wz",
    "r_lat_ema",
    "w_prev",
    "dw_prev",
    "wheel_vel_mean",
    *[f"high_tcn_z_{i}" for i in range(32)],
)

DEFAULT_MID_PT = "./workspace/v2_general/out/V3_MID_BRAKE/exports/iter_399/final.pt"
DEFAULT_HIGH_PT = "./workspace/v2_general/out/V3_HIGH_BRAKE/exports/iter_399/final.pt"
DEFAULT_VEST_PT = "./workspace/v2_general/warm_v3/vest_v2.pt"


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


def _has_flag(argv: list[str], flag: str) -> bool:
    return any(tok == flag or tok.startswith(f"{flag}=") for tok in argv)


def _inject_default_flags(argv: list[str]) -> list[str]:
    out = list(argv)
    kv_defaults = (
        ("--run_name", "V3_SWITCH_RL"),
        ("--max_iter", "400"),
        ("--save_interval", "100"),
        ("--s2r_mix", "0.20,0.30,0.30,0.20"),
        ("--s2r_ramp_iters", "40"),
        ("--s2r_ramp_start", "0.50"),
        ("--wheel_vel_ramp", "35.0,32.5,36.0,40.0,1"),
    )
    for flag, val in kv_defaults:
        if not _has_flag(out, flag):
            out.extend([flag, val])
    if not _has_flag(out, "--priv_critic"):
        out.append("--priv_critic")
    return out


def _parse_int_tuple(spec: str, min_len: int = 1) -> tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in spec.split(",") if x.strip())
    if len(vals) < min_len or any(v <= 0 for v in vals):
        raise ValueError(f"Expected >= {min_len} positive ints, got {spec!r}")
    return vals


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


def _assert_no_std_tensors(obj: Any, prefix: str = "") -> None:
    if isinstance(obj, torch.Tensor):
        if "std" in prefix.lower():
            raise RuntimeError(f"Prohibited 'std' tensor in exported weights: {prefix}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_path = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, torch.Tensor) and "std" in key_path.lower():
                raise RuntimeError(f"Prohibited 'std' tensor in exported weights: {key_path}")
            _assert_no_std_tensors(v, key_path)


def extract_clean_switcher_weights(actor: nn.Module, delta_clip: float) -> dict[str, Any]:
    """Fold obs_normalizer into first Linear layer and export pure 45->64->32->1 ELU MLP (0 std tensors)."""
    mlp = actor.mlp
    lin_layers = [m for m in mlp if isinstance(m, nn.Linear)]
    if len(lin_layers) != 3:
        raise RuntimeError(f"Expected 3 Linear layers in switcher MLP, got {len(lin_layers)}")
    shapes = [(int(l.in_features), int(l.out_features)) for l in lin_layers]
    if shapes != [(SWITCH_IN_DIM, 64), (64, 32), (32, 1)]:
        raise RuntimeError(f"Unexpected switcher MLP shapes: {shapes}")

    w0 = lin_layers[0].weight.detach().cpu().float().clone()
    b0 = lin_layers[0].bias.detach().cpu().float().clone()
    norm = getattr(actor, "obs_normalizer", None)
    if norm is not None and hasattr(norm, "_mean") and hasattr(norm, "_std"):
        mu = norm._mean.detach().cpu().float().reshape(1, -1)
        denom = (norm._std.detach().cpu().float() + float(getattr(norm, "eps", 1e-2))).reshape(1, -1)
        w0 = w0 / denom
        b0 = b0 - (w0 * mu).sum(dim=1)

    seq_sd = {
        "0.weight": w0,
        "0.bias": b0,
        "2.weight": lin_layers[1].weight.detach().cpu().float().clone(),
        "2.bias": lin_layers[1].bias.detach().cpu().float().clone(),
        "4.weight": lin_layers[2].weight.detach().cpu().float().clone(),
        "4.bias": lin_layers[2].bias.detach().cpu().float().clone(),
    }

    # Verify exact parity against live actor.deterministic_output on CPU
    exported_mlp = nn.Sequential(
        nn.Linear(SWITCH_IN_DIM, 64),
        nn.ELU(),
        nn.Linear(64, 32),
        nn.ELU(),
        nn.Linear(32, 1),
    ).eval()
    exported_mlp.load_state_dict(seq_sd, strict=True)
    dev_actor = next(actor.parameters()).device
    x_test = torch.randn(8, SWITCH_IN_DIM, dtype=torch.float32)
    was_training = actor.training
    actor.eval()
    with torch.no_grad():
        y_live = actor(TensorDict({"sw_in": x_test.to(dev_actor)}, batch_size=[8]), stochastic_output=False).cpu()
        y_exp = exported_mlp(x_test)
        diff = float((y_live - y_exp).abs().max().item())
    if was_training:
        actor.train()
    if diff >= 2e-3:
        raise RuntimeError(f"Switcher export parity check failed: max_diff={diff:.3e}")

    bundle = {
        "state_dict": seq_sd,
        "w0": seq_sd["0.weight"],
        "b0": seq_sd["0.bias"],
        "w1": seq_sd["2.weight"],
        "b1": seq_sd["2.bias"],
        "w2": seq_sd["4.weight"],
        "b2": seq_sd["4.bias"],
        "meta": {
            "in_dim": SWITCH_IN_DIM,
            "hidden_dims": [64, 32],
            "out_dim": 1,
            "activation": "elu",
            "obs_normalization_folded": norm is not None,
            "features": list(SWITCH_FEATURE_NAMES),
            "wheel_vel_unit": "rad/s",
            "slew_max": SLEW_MAX,
            "delta_clip": float(delta_clip),
            "prior": {
                "up_vh_min": 4.2,
                "up_cmd_min": 6.5,
                "up_r_lat_max": 0.95,
                "up_dw": 0.04,
                "dn_cmd_max": 6.0,
                "dn_vh_max": 3.9,
                "dn_r_lat_min": 1.20,
                "dn_dw": -0.06,
            },
            "shield": {
                "vh_min": 3.3,
                "cmd_min": 6.0,
                "shield_dw": -0.05,
            },
        },
    }
    _assert_no_std_tensors(bundle)
    return bundle


def _load_vest_net(vest_pt: str, dev: torch.device) -> torch.nn.Module:
    mod = torch.jit.load(vest_pt, map_location=dev).eval()
    if hasattr(mod, "vest_net"):
        mod = mod.vest_net.eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    return mod


class BatchedSwitchEnsemble(nn.Module):
    """Frozen V3_MID_BRAKE + V3_HIGH_BRAKE + V2_VEST with per-branch last_action histories."""

    def __init__(
        self,
        mid_pt: str,
        high_pt: str,
        vest_pt: str,
        num_envs: int,
        device: torch.device | str,
        mid_vx_cap: float = 7.5,
    ) -> None:
        super().__init__()
        self.num_envs = int(num_envs)
        self.dev = torch.device(device)
        self.mid_vx_cap = float(mid_vx_cap)

        self.mid_net = torch.jit.load(mid_pt, map_location=self.dev).eval()
        self.high_net = torch.jit.load(high_pt, map_location=self.dev).eval()
        self.vest_net = _load_vest_net(vest_pt, self.dev)

        for mod in (self.mid_net, self.high_net, self.vest_net):
            for p in mod.parameters():
                p.requires_grad_(False)

        self.register_buffer("curr_idx", self.high_net.idx.detach().clone().to(device=self.dev, dtype=torch.long))
        self.register_buffer("wheel_vel_idx", torch.tensor(WHEEL_VEL_IDX, device=self.dev, dtype=torch.long))

        N = self.num_envs
        # Per-branch 6-frame last_action histories (oldest first, matching obs["actor"][:, 246:342])
        self.hist_mid = torch.zeros((N, 6, 16), dtype=torch.float32, device=self.dev)
        self.hist_high = torch.zeros((N, 6, 16), dtype=torch.float32, device=self.dev)
        self.hist_primed = torch.zeros((N,), dtype=torch.bool, device=self.dev)

        # TCN 25-frame ring buffer for V3_HIGH_BRAKE
        self.tcn_ring = torch.zeros((N, 25, 60), dtype=torch.float32, device=self.dev)
        self.tcn_primed = torch.zeros((N,), dtype=torch.bool, device=self.dev)

        # vest_net two-scale EMA buffers
        self.vest_ema_fast = torch.zeros((N, 60), dtype=torch.float32, device=self.dev)
        self.vest_ema_slow = torch.zeros((N, 60), dtype=torch.float32, device=self.dev)
        self.vest_primed = torch.zeros((N,), dtype=torch.bool, device=self.dev)

        # Lateral/roll ripple EMA buffers
        self.gy_ema = torch.zeros((N,), dtype=torch.float32, device=self.dev)
        self.r_lat_ema = torch.zeros((N,), dtype=torch.float32, device=self.dev)
        self.rip_primed = torch.zeros((N,), dtype=torch.bool, device=self.dev)

        # RL mid <-> high blend state
        self.w_cur = torch.zeros((N,), dtype=torch.float32, device=self.dev)
        self.dw_prev = torch.zeros((N,), dtype=torch.float32, device=self.dev)

        # Cached current-step tensors (updated exactly once per env step/reset via prepare_obs)
        self.last_x = torch.zeros((N, 360), dtype=torch.float32, device=self.dev)
        self.last_x_high = torch.zeros((N, 360), dtype=torch.float32, device=self.dev)
        self.last_z = torch.zeros((N, 32), dtype=torch.float32, device=self.dev)
        self.last_vh = torch.zeros((N,), dtype=torch.float32, device=self.dev)
        self.last_cmd_vx = torch.zeros((N,), dtype=torch.float32, device=self.dev)
        self.last_r_lat_ema = torch.zeros((N,), dtype=torch.float32, device=self.dev)
        self.last_sw_in = torch.zeros((N, SWITCH_IN_DIM), dtype=torch.float32, device=self.dev)

    def reset_envs(self, dones: torch.Tensor | None = None) -> None:
        if dones is None:
            self.hist_mid.zero_()
            self.hist_high.zero_()
            self.hist_primed.zero_()
            self.tcn_ring.zero_()
            self.tcn_primed.zero_()
            self.vest_ema_fast.zero_()
            self.vest_ema_slow.zero_()
            self.vest_primed.zero_()
            self.gy_ema.zero_()
            self.r_lat_ema.zero_()
            self.rip_primed.zero_()
            self.w_cur.zero_()
            self.dw_prev.zero_()
            return
        if not dones.any():
            return
        self.hist_mid[dones] = 0.0
        self.hist_high[dones] = 0.0
        self.hist_primed[dones] = False
        self.tcn_primed[dones] = False
        self.vest_primed[dones] = False
        self.rip_primed[dones] = False
        self.r_lat_ema[dones] = 0.0
        self.w_cur[dones] = 0.0
        self.dw_prev[dones] = 0.0

    @torch.no_grad()
    def prepare_obs(self, x: torch.Tensor) -> torch.Tensor:
        """Advance estimators/rings once for the current env obs and cache 45-d switcher obs."""
        N = x.shape[0]

        # 0. Prime per-branch last_action histories on reset rows
        unp_h = ~self.hist_primed
        if unp_h.any():
            la = x[unp_h, 246:342].reshape(-1, 6, 16)
            self.hist_mid[unp_h] = la
            self.hist_high[unp_h] = la
            self.hist_primed[unp_h] = True

        x_high = x.clone()
        x_high[:, 246:342] = self.hist_high.reshape(N, 96)

        curr_raw = torch.index_select(x, 1, self.curr_idx)
        curr_high = torch.index_select(x_high, 1, self.curr_idx)

        # 1. TCN 25-frame ring (using high branch's own last_action history)
        unp_t = ~self.tcn_primed
        if unp_t.any():
            self.tcn_ring[unp_t] = curr_high[unp_t].unsqueeze(1).expand(-1, 25, 60)
            self.tcn_primed[unp_t] = True
        p_t = ~unp_t
        if p_t.any():
            self.tcn_ring[p_t] = torch.cat((self.tcn_ring[p_t, 1:, :], curr_high[p_t].unsqueeze(1)), dim=1)
        z = self.high_net.enc(self.tcn_ring)

        # 2. V2_VEST speed estimate (using true executed obs["actor"])
        unp_v = ~self.vest_primed
        if unp_v.any():
            self.vest_ema_fast[unp_v] = curr_raw[unp_v]
            self.vest_ema_slow[unp_v] = curr_raw[unp_v]
            self.vest_primed[unp_v] = True
        p_v = ~unp_v
        if p_v.any():
            self.vest_ema_fast[p_v] = self.vest_ema_fast[p_v] * (25.0 / 27.0) + curr_raw[p_v] * (2.0 / 27.0)
            self.vest_ema_slow[p_v] = self.vest_ema_slow[p_v] * (50.0 / 51.0) + curr_raw[p_v] * (1.0 / 51.0)
        vest_feat = torch.cat((x, self.vest_ema_fast, self.vest_ema_slow), dim=1)
        vh_est = self.vest_net(vest_feat).reshape(-1)

        # 3. Body / command / ripple signals from delayed obs
        cmd_vx = x[:, 15]
        cmd_vy = x[:, 16]
        cmd_wz = x[:, 17]
        wx = x[:, 33] * 4.0
        wy = x[:, 34] * 4.0
        wz = x[:, 35] * 4.0
        gx = x[:, 51]
        gy = x[:, 52]

        unp_r = ~self.rip_primed
        if unp_r.any():
            self.gy_ema[unp_r] = gy[unp_r]
            self.rip_primed[unp_r] = True
        p_r = ~unp_r
        if p_r.any():
            self.gy_ema[p_r] = self.gy_ema[p_r] + (1.0 / 26.0) * (gy[p_r] - self.gy_ema[p_r])
        dgy = gy - self.gy_ema
        r_inst = torch.maximum(dgy.abs() / 0.18, wx.abs() / 4.0)
        self.r_lat_ema = self.r_lat_ema + (2.0 / 27.0) * (r_inst - self.r_lat_ema)

        dq_w = torch.index_select(x, 1, self.wheel_vel_idx) * 20.0
        wheel_vel_mean = dq_w.abs().mean(dim=1)

        self.last_x = x
        self.last_x_high = x_high
        self.last_z = z
        self.last_vh = vh_est
        self.last_cmd_vx = cmd_vx
        self.last_r_lat_ema = self.r_lat_ema

        sw_head = torch.stack(
            (
                vh_est,
                cmd_vx,
                cmd_vy,
                cmd_wz,
                gx,
                gy,
                wx,
                wy,
                wz,
                self.r_lat_ema,
                self.w_cur,
                self.dw_prev,
                wheel_vel_mean,
            ),
            dim=1,
        )
        self.last_sw_in = torch.cat((sw_head, z), dim=1)
        return self.last_sw_in

    @torch.no_grad()
    def _eval_high_mlp(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        hn = self.high_net
        h = hn.act(hn.l0(x) + hn.wz(z))
        h = hn.act(hn.l1(h))
        h = hn.act(hn.l2(h))
        return hn.l3(h)

    @torch.no_grad()
    def step_blend(self, delta_dw_raw: torch.Tensor, delta_clip: float) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute bounded, safety-shielded blend weight w, blended 16-d action, and update per-branch histories."""
        x = self.last_x
        x_high = self.last_x_high
        z = self.last_z
        vh = self.last_vh
        cmd_vx = self.last_cmd_vx
        r_ema = self.last_r_lat_ema
        N = x.shape[0]

        delta_dw = torch.clamp(delta_dw_raw.reshape(-1), -delta_clip, delta_clip)

        # Velocity-gated base prior
        up_cond = (vh >= 4.2) & (cmd_vx >= 6.5) & (r_ema < 0.95)
        dn_cond = (cmd_vx < 6.0) | (vh < 3.9) | (r_ema > 1.2)
        dw_prior = torch.zeros_like(cmd_vx)
        dw_prior = torch.where(up_cond, torch.full_like(dw_prior, 0.04), dw_prior)
        dw_prior = torch.where(dn_cond, torch.full_like(dw_prior, -0.06), dw_prior)

        dw_raw = dw_prior + delta_dw
        dw_normal = torch.clamp(dw_raw, -SLEW_MAX, SLEW_MAX)

        # Hard Safety Shield: w_tgt = 0 (dw = -0.05) whenever vh_est < 3.3 or cmd_vx < 6.0
        shield_off = (vh < 3.3) | (cmd_vx < 6.0)
        dw_cmd = torch.where(shield_off, torch.full_like(dw_normal, -SLEW_MAX), dw_normal)

        w_old = self.w_cur
        w_new = torch.clamp(w_old + dw_cmd, 0.0, 1.0)
        dw_actual = w_new - w_old

        a_mid = torch.zeros((N, 16), dtype=x.dtype, device=self.dev)
        a_high = torch.zeros((N, 16), dtype=x.dtype, device=self.dev)

        m_mid = w_new < (1.0 - 1e-4)
        m_high = w_new > 1e-4

        if m_mid.any():
            if m_mid.all():
                xm = x.clone()
                xm[:, 0:18:3] = torch.clamp(xm[:, 0:18:3], max=self.mid_vx_cap)
                xm[:, 246:342] = self.hist_mid.reshape(N, 96)
                a_mid = self.mid_net(xm).reshape(N, 16)
            else:
                idx = m_mid.nonzero(as_tuple=False).squeeze(-1)
                xm = x[idx].clone()
                xm[:, 0:18:3] = torch.clamp(xm[:, 0:18:3], max=self.mid_vx_cap)
                xm[:, 246:342] = self.hist_mid[idx].reshape(-1, 96)
                a_mid[idx] = self.mid_net(xm).reshape(-1, 16)

        if m_high.any():
            if m_high.all():
                a_high = self._eval_high_mlp(x_high, z).reshape(N, 16)
            else:
                idx = m_high.nonzero(as_tuple=False).squeeze(-1)
                a_high[idx] = self._eval_high_mlp(x_high[idx], z[idx]).reshape(-1, 16)

        w1 = w_new.unsqueeze(1)
        a_robot = (1.0 - w1) * a_mid + w1 * a_high

        # Maintain per-branch last_action histories cleanly (synchronized outside transitions)
        mid_push = torch.where((w_new >= 1.0 - 1e-4).unsqueeze(1), a_high, a_mid)
        high_push = torch.where((w_new <= 1e-4).unsqueeze(1), a_mid, a_high)
        self.hist_mid[:, :-1] = self.hist_mid[:, 1:].clone()
        self.hist_mid[:, -1] = mid_push
        self.hist_high[:, :-1] = self.hist_high[:, 1:].clone()
        self.hist_high[:, -1] = high_push

        info = {
            "w_old": w_old,
            "w_new": w_new,
            "dw_actual": dw_actual,
            "dw_prev": self.dw_prev,
            "delta_dw": delta_dw,
            "shield_off": shield_off,
            "vh_est": vh,
            "r_lat_ema": r_ema,
        }
        self.w_cur = w_new
        self.dw_prev = dw_actual
        return a_robot, info


def _build_switch_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--mid_pt", type=str, default=os.environ.get("SWITCH_MID_PT", DEFAULT_MID_PT))
    ap.add_argument("--high_pt", type=str, default=os.environ.get("SWITCH_HIGH_PT", DEFAULT_HIGH_PT))
    ap.add_argument("--vest_pt", type=str, default=os.environ.get("SWITCH_VEST_PT", DEFAULT_VEST_PT))
    ap.add_argument("--mid_vx_cap", type=float, default=7.5)
    ap.add_argument("--sw_std", type=float, default=0.035, help="Initial Gaussian std on delta_dw")
    ap.add_argument("--sw_ent", type=float, default=0.002, help="PPO entropy coefficient")
    ap.add_argument("--sw_lr", type=float, default=3.0e-4, help="PPO learning rate")
    ap.add_argument("--delta_clip", type=float, default=DELTA_CLIP_DEFAULT, help="Clamp bound on delta_dw")
    ap.add_argument("--critic_hidden", type=str, default="256,128,64")
    ap.add_argument("--warm_start", type=str, default="")
    return ap


def main() -> None:
    sw_ap = _build_switch_arg_parser()
    SW, REST = sw_ap.parse_known_args()
    REST = _strip_arg_flag(REST, "--sym_loss") + ["--sym_loss", "0.0"]
    REST = _strip_arg_flag(REST, "--warm_start") + ["--warm_start", ""]
    REST = _inject_default_flags(REST)
    sys.argv = [sys.argv[0]] + REST

    for path_flag, path_val in (
        ("--mid_pt", SW.mid_pt),
        ("--high_pt", SW.high_pt),
        ("--vest_pt", SW.vest_pt),
    ):
        if not os.path.isfile(path_val):
            raise SystemExit(f"[ERROR] {path_flag} not found: {path_val}")

    import train_sf as TSF  # noqa: E402

    TSF.SF.unified = False
    critic_hidden = _parse_int_tuple(SW.critic_hidden, min_len=2)
    orig_sf_patch = TSF.patched_run_train

    def patched_switch_train(orig):
        def after_sf(task_id, cfg, log_dir):
            import mjlab.scripts.train as MT
            from mjlab.managers.observation_manager import ObservationTermCfg
            from mjlab.rl import RslRlVecEnvWrapper

            env_cfg = cfg.env
            if TSF.SF.priv_critic and "critic" in env_cfg.observations:
                env_cfg.observations["critic"].terms["sw_terrain_roughness"] = ObservationTermCfg(
                    func=terrain_roughness_obs,
                    clip=(-10.0, 10.0),
                )
            TSF.RT10.add_nan_guard(env_cfg)

            # Configure tiny 45 -> 64 -> 32 -> 1 actor (obs_normalization=True) + privileged critic
            cfg.agent.obs_groups = {"actor": ("sw_in",), "critic": ("critic", "sw_critic_extra")}
            cfg.agent.actor.class_name = "MLPModel"
            cfg.agent.actor.hidden_dims = (64, 32)
            cfg.agent.actor.activation = "elu"
            cfg.agent.actor.obs_normalization = True
            cfg.agent.actor.distribution_cfg = {
                "class_name": "GaussianDistribution",
                "init_std": float(SW.sw_std),
                "std_type": "scalar",
                "std_range": (1e-4, 0.12),
            }
            cfg.agent.critic.hidden_dims = critic_hidden
            cfg.agent.critic.obs_normalization = True
            cfg.agent.algorithm.entropy_coef = float(SW.sw_ent)
            cfg.agent.algorithm.learning_rate = float(SW.sw_lr)
            cfg.agent.algorithm.symmetry_cfg = None
            cfg.agent.clip_actions = None

            class SwitchVecEnv(RslRlVecEnvWrapper):
                """1-D bounded smooth-blend gait switcher env over frozen V3_MID_BRAKE + V3_HIGH_BRAKE."""

                def __init__(self, env, clip_actions=None):
                    super().__init__(env, clip_actions=None)
                    self.num_actions = 1
                    self.delta_clip = float(SW.delta_clip)
                    self.ens = BatchedSwitchEnsemble(
                        mid_pt=SW.mid_pt,
                        high_pt=SW.high_pt,
                        vest_pt=SW.vest_pt,
                        num_envs=self.num_envs,
                        device=self.device,
                        mid_vx_cap=float(SW.mid_vx_cap),
                    )
                    obs0 = super().get_observations()
                    self.ens.prepare_obs(obs0["actor"])
                    self._attach_obs(obs0)

                def _attach_obs(self, obs: TensorDict) -> TensorDict:
                    sw_in = self.ens.last_sw_in
                    obs["sw_in"] = sw_in
                    rob = self.unwrapped.scene["robot"].data
                    obs["sw_critic_extra"] = torch.cat((sw_in, rob.root_link_lin_vel_b, rob.root_link_ang_vel_b), dim=1)
                    return obs

                def get_observations(self) -> TensorDict:
                    return self._attach_obs(super().get_observations())

                def reset(self):
                    obs, extras = super().reset()
                    self.ens.reset_envs(None)
                    self.ens.prepare_obs(obs["actor"])
                    return self._attach_obs(obs), extras

                def step(self, actions: torch.Tensor):
                    a_robot, info = self.ens.step_blend(actions[:, 0], self.delta_clip)
                    obs_dict, _rew, terminated, truncated, extras = self.env.step(a_robot)
                    obs = TensorDict(obs_dict, batch_size=[self.num_envs])
                    dones = terminated | truncated

                    u = self.unwrapped
                    rob = u.scene["robot"].data
                    v = rob.root_link_lin_vel_b
                    wv = rob.root_link_ang_vel_b
                    g = rob.projected_gravity_b
                    cmd = u.command_manager.get_command("twist")
                    cx, cz = cmd[:, 0], cmd[:, 2]

                    w_new = info["w_new"]
                    dw = info["dw_actual"]
                    dw_prev = info["dw_prev"]

                    # 1. Strong speed tracking
                    r_track = 2.5 * torch.exp(-(v[:, 0] - cx).abs() / (0.6 + 0.1 * cx.abs()))

                    # 2. Orientation & angular rate penalty, 3.0x amplified during transition (0.05 < w < 0.95)
                    in_trans = (w_new > 0.05) & (w_new < 0.95)
                    trans_mult = 1.0 + 2.0 * in_trans.float()
                    r_ori = trans_mult * (-3.0 * (g[:, 0] ** 2 + g[:, 1] ** 2) - 0.3 * (wv[:, 0] ** 2 + wv[:, 1] ** 2))

                    # 3. Yaw spike penalty
                    r_yaw = -0.4 * (wv[:, 2] - cz).abs()

                    # 4. Chatter / oscillation penalty
                    r_chatter = -1.5 * dw.abs() - 2.0 * torch.relu(-dw * dw_prev)

                    # 5. Self-collision & fall penalty
                    if "self_collision" in getattr(u.scene, "sensors", {}):
                        fh = u.scene["self_collision"].data.force_history
                        sc = (torch.norm(fh, dim=-1) > 1.0).flatten(1).any(dim=1).float()
                    else:
                        sc = torch.zeros_like(cx)
                    r_sc = -3.0 * sc
                    fall = terminated & ~truncated
                    r_fall = -10.0 * fall.float()

                    rew = torch.nan_to_num(
                        r_track + r_ori + r_yaw + r_chatter + r_sc + r_fall,
                        nan=0.0,
                        posinf=0.0,
                        neginf=-10.0,
                    )

                    if dones.any():
                        self.ens.reset_envs(dones)
                    self.ens.prepare_obs(obs["actor"])

                    lg = extras.setdefault("log", {})
                    rev = ((dw * dw_prev) < -1e-6).float()
                    roll_deg = torch.atan2(g[:, 1], -g[:, 2].clamp(max=-1e-4)).abs() * (180.0 / math.pi)
                    hi = cx >= 8.0
                    if hi.any():
                        lg["Switch/w_high_at_cmd_hi"] = float(w_new[hi].mean())
                        lg["Switch/vx_at_cmd_hi"] = float(v[hi, 0].mean())
                    if in_trans.any():
                        lg["Switch/trans_roll_deg"] = float(roll_deg[in_trans].mean())
                    lg["Switch/w_high"] = float(w_new.mean())
                    lg["Switch/w_mid"] = float((1.0 - w_new).mean())
                    lg["Switch/chatter_reversals"] = float(rev.mean())
                    lg["Switch/dw_abs"] = float(dw.abs().mean())
                    lg["Switch/delta_dw_abs"] = float(info["delta_dw"].abs().mean())
                    lg["Switch/roll_deg"] = float(roll_deg.mean())
                    lg["Switch/fall_rate"] = float(fall.float().mean())
                    lg["Switch/sc_rate"] = float(sc.mean())
                    lg["Switch/vx"] = float(v[:, 0].mean())
                    lg["Switch/vh_est"] = float(info["vh_est"].mean())
                    lg["Switch/r_lat_ema"] = float(info["r_lat_ema"].mean())
                    lg["Switch/shield_frac"] = float(info["shield_off"].float().mean())
                    lg["Switch/r_track"] = float(r_track.mean())
                    lg["Switch/r_ori"] = float(r_ori.mean())
                    lg["Switch/r_chatter"] = float(r_chatter.mean())

                    if not self.cfg.is_finite_horizon:
                        extras["time_outs"] = truncated
                    return self._attach_obs(obs), rew, dones.to(dtype=torch.long), extras

            MT.RslRlVecEnvWrapper = SwitchVecEnv

            syms = TSF.TU._resolve_teacher_symbols()
            Runner = syms["runner_cls"]
            orig_init = Runner.__init__
            orig_save = Runner.save

            def init_switch_runner(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
                orig_init(self, env, train_cfg, log_dir=log_dir, device=device, **kwargs)
                actor = getattr(self.alg, "_raw_actor", self.alg.actor)
                lin_layers = [m for m in actor.mlp if isinstance(m, nn.Linear)]
                if SW.warm_start.strip():
                    ck = torch.load(SW.warm_start.strip(), map_location="cpu", weights_only=False)
                    if "actor_state_dict" in ck:
                        actor.load_state_dict(ck["actor_state_dict"], strict=True)
                    if "critic_state_dict" in ck:
                        critic = getattr(self.alg, "_raw_critic", self.alg.critic)
                        critic.load_state_dict(ck["critic_state_dict"], strict=True)
                    print(f"[switch_rl] warm-started from {SW.warm_start.strip()}", flush=True)
                else:
                    with torch.no_grad():
                        lin_layers[-1].weight.zero_()
                        lin_layers[-1].bias.zero_()
                    print(
                        "[switch_rl] zero-init actor last layer: iter 0 = pure base prior + safety shield", flush=True
                    )

            Runner.__init__ = init_switch_runner

            def save_switch_runner(self, path: str, infos=None) -> None:
                orig_save(self, path, infos)
                actor = getattr(self.alg, "_raw_actor", self.alg.actor)
                export_bundle = extract_clean_switcher_weights(actor, float(SW.delta_clip))
                weights_path = os.path.join(os.path.dirname(path), "switch_rl_weights.pt")
                torch.save(export_bundle, weights_path)
                print(f"[switch_rl] exported {weights_path} (0 std tensors)", flush=True)

            Runner.save = save_switch_runner

            print(
                f"[switch_rl] V3 Bounded 1D Switcher ON: in_dim={SWITCH_IN_DIM} (64->32->1 ELU, obs_norm=True), "
                f"sw_std={float(SW.sw_std):g}, sw_ent={float(SW.sw_ent):g}, sw_lr={float(SW.sw_lr):g}, "
                f"delta_clip={float(SW.delta_clip):g}",
                flush=True,
            )
            return orig(task_id, cfg, log_dir)

        return orig_sf_patch(after_sf)

    TSF.patched_run_train = patched_switch_train
    TSF.main()


if __name__ == "__main__":
    main()
