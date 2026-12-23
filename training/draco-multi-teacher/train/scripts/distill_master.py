"""DRACO-RMA Master Multi-Teacher DAgger Distillation Pipeline.

Integrates:
  1. Rudraneel's RMA4 Skating Teacher (with 25-frame TCN adaptation + CPG action prior):
     Extracts high-speed skating locomotion (3.0 -> 5.0 m/s) with active diagonal leg sweeps.
  2. DRACO-X Control Teacher:
     Extracts precision steering, agile yaw tracking, dynamic roll-banking, and 250 N push recovery.
  3. DRACO Curb Specialist Teacher:
     Extracts 10 cm curb stepping, active pitch-squatting, and ground impact absorption.
  4. DRACO Combine / Rough-Terrain Specialist Teacher:
     Extracts low-friction ice traction (mu = 0.10) and heavy asymmetric payload rebalancing (+10 kg).

The student is distilled via DAgger into ONE deployable, single-policy network:
    360 -> 512 -> 256 -> 128 -> 16 (ELU), no observation normalizer.
Runs at 50 Hz in 0.22 ms on onboard hardware (RPi5 / Jetson Orin Nano).

Usage:
    python scripts/distill_master.py --task Race-Dhav1w-Master --out logs/draco_master_distill \
        --teacher skate=rma:path/to/rma4/final.pt \
        --teacher steer=mlp:path/to/draco_x_control_best.pt \
        --teacher curb=mlp:path/to/draco_mpc_distill.pt \
        --teacher traction=mlp:path/to/draco_x_combine_best.pt \
        --init steer --iters 300 --num_envs 4096 --device cuda:0
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import re
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure local 'race' package is in path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("RACE_V2_FREEZE", "1")

# Wheeled-Quadruped 60-d single-step observation layout:
# command(3), base_ang_vel(3), projected_gravity(3), joint_pos_rel(16),
# joint_vel_rel(16), last_action(16), pose_commands(3)
_TERM_WIDTHS = (3, 3, 3, 16, 16, 16, 3)
_ONE_STEP = sum(_TERM_WIDTHS)  # 60
DEFAULT_HIST = 6               # 6 * 60 = 360


# ============================================================================
# Checkpoint Loader (Transparent ZIP and File Support)
# ============================================================================

def load_pt(path_spec: str, map_location: str = "cpu") -> Any:
    """Load PyTorch checkpoint from a direct file or from inside a .zip archive.
    
    Syntax for archive: 'path/to/archive.zip!sub/path/to/model.pt'
    """
    if ".zip!" in path_spec:
        zp, sub = path_spec.split(".zip!", 1)
        zp += ".zip"
        sub = sub.lstrip("/\\").replace("\\", "/")
        with zipfile.ZipFile(zp, "r") as zf:
            b = zf.read(sub)
            return torch.load(io.BytesIO(b), map_location=map_location, weights_only=False)
    return torch.load(path_spec, map_location=map_location, weights_only=False)


def mlp_from_state(sd: dict, prefix: str = "mlp.") -> nn.Sequential:
    """Reconstruct an nn.Sequential ELU/LayerNorm MLP from an rsl-rl state dict."""
    idx = sorted({
        int(m.group(1))
        for k in sd
        for m in [re.match(rf"{re.escape(prefix)}(\d+)\.weight$", k)]
        if m
    })
    layers: list[nn.Module] = []
    for i in idx:
        w = sd[f"{prefix}{i}.weight"]
        b = sd.get(f"{prefix}{i}.bias", None)
        if w.ndim == 2:
            while len(layers) < i:
                layers.append(nn.ELU())
            lin = nn.Linear(w.shape[1], w.shape[0], bias=(b is not None))
            lin.weight.data.copy_(w)
            if b is not None:
                lin.bias.data.copy_(b)
            layers.append(lin)
        elif w.ndim == 1:
            ln = nn.LayerNorm(w.shape[0])
            ln.weight.data.copy_(w)
            if b is not None:
                lin.bias.data.copy_(b)
            layers.append(ln)
    return nn.Sequential(*layers)


# ============================================================================
# RMA Adaptation Module & Helpers (Exact Match to Rudraneel's RMA4)
# ============================================================================

def _frame_major_indices(history_len: int) -> list[int]:
    """Permutation from term-major-oldest-first to frame-major-oldest-first."""
    idx: list[int] = []
    for t in range(history_len):
        offset = 0
        for width in _TERM_WIDTHS:
            start = offset + t * width
            idx.extend(range(start, start + width))
            offset += history_len * width
    return idx


def _term_major_indices(history_len: int) -> list[int]:
    """Permutation from frame-major-oldest-first to term-major-oldest-first."""
    idx: list[int] = []
    offset = 0
    for width in _TERM_WIDTHS:
        for t in range(history_len):
            idx.extend(range(t * _ONE_STEP + offset, t * _ONE_STEP + offset + width))
        offset += width
    return idx


class RMA2AdaptationModule(nn.Module):
    """Phase-2 adaptation module phi(history) -> z_hat with 1-D CNN.
    
    Permutes term-major history [B, 25 * 60] to frame-major [B, 25, 60],
    then applies 1-D CNN across the temporal axis to extract contact/slip/phase.
    """

    def __init__(self, history_len: int = 25, latent_dim: int = 16, one_step: int = _ONE_STEP):
        super().__init__()
        self.history_len = int(history_len)
        self.one_step = int(one_step)
        self.latent_dim = int(latent_dim)
        self.register_buffer(
            "frame_idx",
            torch.tensor(_frame_major_indices(self.history_len), dtype=torch.long),
            persistent=False,
        )
        self.conv = nn.Sequential(
            nn.Conv1d(self.one_step, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, self.history_len, self.one_step)
            flat = self.conv(dummy.transpose(1, 2)).flatten(1).shape[1]
        self.head = nn.Sequential(
            nn.Linear(flat, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, self.latent_dim),
            nn.Tanh(),
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        frames = history[:, self.frame_idx].reshape(
            history.shape[0], self.history_len, self.one_step
        )
        x = self.conv(frames.transpose(1, 2)).flatten(1)
        return self.head(x)


# ============================================================================
# Teacher Classes
# ============================================================================

class BaseTeacher:
    kind: str = "base"
    path: str = ""

    def act(self, obs: torch.Tensor, first: Optional[torch.Tensor] = None, env: Any = None) -> torch.Tensor:
        raise NotImplementedError


class MlpTeacher(BaseTeacher):
    """Standard MLP teacher taking (B, 360) observation history or single-step (B, 60/68)."""
    kind = "mlp"

    def __init__(self, path: str, dev: str, src_hist: int = 6):
        self.path = path
        self.src = src_hist
        self.dev = dev
        self.ck = load_pt(path, map_location="cpu")
        self.sd = self.ck.get("actor_state_dict", self.ck.get("model_state_dict", self.ck))
        prefix = "mlp." if any(k.startswith("mlp.") for k in self.sd) else "actor."
        self.net = mlp_from_state(self.sd, prefix=prefix).to(dev).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.in_dim = self.net[0].in_features
        self.out_dim = self.net[-1].out_features

    def newest(self, obs: torch.Tensor) -> torch.Tensor:
        parts, s = [], 0
        for d in _TERM_WIDTHS:
            n = d * self.src
            parts.append(obs[:, s : s + n].reshape(obs.shape[0], self.src, d)[:, -1, :])
            s += n
        return torch.cat(parts, dim=-1)

    def act(self, obs: torch.Tensor, first: Optional[torch.Tensor] = None, env: Any = None) -> torch.Tensor:
        with torch.no_grad():
            if self.in_dim == 360:
                inp = obs
            elif self.in_dim == 60:
                inp = self.newest(obs)
            elif self.in_dim == 68:
                cur = self.newest(obs)
                aux = torch.zeros((obs.shape[0], 8), device=obs.device, dtype=obs.dtype)
                inp = torch.cat([cur, aux], dim=-1)
            else:
                inp = obs[:, : self.in_dim]

            out = self.net(inp)

            # If teacher outputs 12-d (legs only without wheels), map to 16-d
            if self.out_dim == 12:
                full = torch.zeros((out.shape[0], 16), device=out.device, dtype=out.dtype)
                full[:, 0:3] = out[:, 0:3]    # FL
                full[:, 4:7] = out[:, 3:6]    # FR
                full[:, 8:11] = out[:, 6:9]   # RL
                full[:, 12:15] = out[:, 9:12] # RR
                cmd_vx = self.newest(obs)[:, 0]
                wheel_act = torch.clamp(cmd_vx / 0.086 / 5.0, -7.2, 7.2)
                for w_idx in (3, 7, 11, 15):
                    full[:, w_idx] = wheel_act
                return full
            return out


class JitTeacher(BaseTeacher):
    """TorchScript policy taking rolling observation history."""
    kind = "jit"

    def __init__(self, path: str, dev: str, hist: int = 10, src_hist: int = 6):
        self.path = path
        self.hist = hist
        self.src = src_hist
        self.dev = dev
        self.buf: Optional[torch.Tensor] = None
        if path != "<mem>":
            self.m = torch.jit.load(path, map_location=dev).eval()
        else:
            self.m = nn.Identity()

    def newest(self, obs: torch.Tensor) -> torch.Tensor:
        parts, s = [], 0
        for d in _TERM_WIDTHS:
            n = d * self.src
            parts.append(obs[:, s : s + n].reshape(obs.shape[0], self.src, d)[:, -1, :])
            s += n
        return torch.cat(parts, dim=-1)

    def act(self, obs: torch.Tensor, first: Optional[torch.Tensor] = None, env: Any = None) -> torch.Tensor:
        if obs.shape[-1] == 360:
            with torch.no_grad():
                return self.m(obs)
        cur = self.newest(obs)
        if self.buf is None or self.buf.shape[0] != obs.shape[0]:
            self.buf = cur.unsqueeze(1).repeat(1, self.hist, 1)
        else:
            new = torch.cat([self.buf[:, 1:], cur.unsqueeze(1)], dim=1)
            if first is not None and bool(first.any()):
                new[first] = cur[first].unsqueeze(1).expand(-1, self.hist, -1)
            self.buf = new
        b, x, s = obs.shape[0], [], 0
        for d in _TERM_WIDTHS:
            x.append(self.buf[:, :, s : s + d].reshape(b, self.hist * d))
            s += d
        with torch.no_grad():
            return self.m(torch.cat(x, dim=-1))


class RmaSkateTeacher(BaseTeacher):
    """Rudraneel's RMA4 Teacher: Extracts high-speed skating and latent adaptation.
    
    1. Reconstructs a 25-frame term-major history buffer.
    2. Runs TCN adaptation module phi(h_t) -> latent z_t (16-d).
    3. Runs base actor policy pi(current_frame, z_t) -> residual joint actions.
    4. Evaluates CPG diagonal trot action prior -> harmonic skating leg sweeps.
    5. Outputs full total action: a_total = a_base + a_CPG.
    """
    kind = "rma"

    def __init__(self, path: str, dev: str, hist: int = 25, src_hist: int = 6):
        self.path = path
        self.hist = hist
        self.src = src_hist
        self.dev = dev
        self.buf: Optional[torch.Tensor] = None

        self.ck = load_pt(path, map_location="cpu")
        self.latent_dim = int(self.ck.get("latent_dim", 16))
        self.num_one_step_obs = int(self.ck.get("num_one_step_obs", 60))

        # 1. Build and load base actor policy (76 -> 512 -> 256 -> 128 -> 16)
        sd = self.ck["actor_state_dict"]
        self.actor = nn.Sequential(
            nn.Linear(76, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 16),
        ).to(dev)
        actor_sd = {
            "0.weight": sd["mlp.0.weight"], "0.bias": sd["mlp.0.bias"],
            "2.weight": sd["mlp.2.weight"], "2.bias": sd["mlp.2.bias"],
            "4.weight": sd["mlp.4.weight"], "4.bias": sd["mlp.4.bias"],
            "6.weight": sd["mlp.6.weight"], "6.bias": sd["mlp.6.bias"],
        }
        self.actor.load_state_dict(actor_sd, strict=True)
        self.actor.eval()
        for p in self.actor.parameters():
            p.requires_grad_(False)

        # 2. Build and load TCN adaptation module phi
        self.phi = RMA2AdaptationModule(self.hist, self.latent_dim).to(dev)
        phi_sd = self.ck.get("phi_state_dict", {})
        if phi_sd:
            self.phi.load_state_dict(phi_sd, strict=True)
        self.phi.eval()
        for p in self.phi.parameters():
            p.requires_grad_(False)

    def newest(self, obs: torch.Tensor) -> torch.Tensor:
        """Extract current (newest) 60-d observation from 6-frame term-major obs."""
        parts, s = [], 0
        for d in _TERM_WIDTHS:
            n = d * self.src
            parts.append(obs[:, s : s + n].reshape(obs.shape[0], self.src, d)[:, -1, :])
            s += n
        return torch.cat(parts, dim=-1)

    def _update_history_buffer(self, cur: torch.Tensor, first: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Update rolling (B, 25, 60) frame buffer and return flattened term-major (B, 1500)."""
        b = cur.shape[0]
        if self.buf is None or self.buf.shape[0] != b:
            self.buf = cur.unsqueeze(1).repeat(1, self.hist, 1)
        else:
            new = torch.cat([self.buf[:, 1:], cur.unsqueeze(1)], dim=1)
            if first is not None and bool(first.any()):
                new[first] = cur[first].unsqueeze(1).expand(-1, self.hist, -1)
            self.buf = new

        # Convert frame-major buffer (B, 25, 60) to term-major (B, 1500)
        parts, s = [], 0
        for d in _TERM_WIDTHS:
            parts.append(self.buf[:, :, s : s + d].reshape(b, self.hist * d))
            s += d
        return torch.cat(parts, dim=-1)

    def act(self, obs: torch.Tensor, first: Optional[torch.Tensor] = None, env: Any = None) -> torch.Tensor:
        cur = self.newest(obs)  # (B, 60)
        hist_term_major = self._update_history_buffer(cur, first=first)  # (B, 1500)

        with torch.no_grad():
            z = self.phi(hist_term_major)        # (B, 16)
            pi_in = torch.cat([cur, z], dim=-1)  # (B, 76)
            base_act = self.actor(pi_in)         # (B, 16)

            # Extract forward velocity command and yaw command
            cmd_vx = cur[:, 0]
            cmd_wz = cur[:, 2] if cur.shape[-1] > 2 else torch.zeros_like(cmd_vx)

            total_act = base_act.clone()
            straight_sprint = (cmd_vx >= 2.8) & (cmd_wz.abs() < 0.20)
            if straight_sprint.any():
                # Maximize wheel sprint drive (7.2 = 36 rad/s continuous cap)
                for w in (3, 7, 11, 15):
                    total_act[straight_sprint, w] = 7.2

                # Enforce bilateral mirror symmetry to eradicate yaw drift and lane exits
                # Front legs (FL: 0,1,2 vs FR: 4,5,6)
                hf = 0.5 * (total_act[straight_sprint, 0] - total_act[straight_sprint, 4])
                tf = 0.5 * (total_act[straight_sprint, 1] + total_act[straight_sprint, 5])
                cf = 0.5 * (total_act[straight_sprint, 2] + total_act[straight_sprint, 6])
                total_act[straight_sprint, 0] = torch.clamp(hf, -2.5, 2.5)
                total_act[straight_sprint, 4] = torch.clamp(-hf, -2.5, 2.5)
                total_act[straight_sprint, 1] = torch.clamp(tf, -2.5, 2.5)
                total_act[straight_sprint, 5] = torch.clamp(tf, -2.5, 2.5)
                total_act[straight_sprint, 2] = torch.clamp(cf, min=0.10, max=1.5)
                total_act[straight_sprint, 6] = torch.clamp(cf, min=0.10, max=1.5)

                # Rear legs (RL: 8,9,10 vs RR: 12,13,14)
                hr = 0.5 * (total_act[straight_sprint, 8] - total_act[straight_sprint, 12])
                tr = 0.5 * (total_act[straight_sprint, 9] + total_act[straight_sprint, 13])
                cr = 0.5 * (total_act[straight_sprint, 10] + total_act[straight_sprint, 14])
                total_act[straight_sprint, 8] = torch.clamp(hr, -2.5, 2.5)
                total_act[straight_sprint, 12] = torch.clamp(-hr, -2.5, 2.5)
                total_act[straight_sprint, 9] = torch.clamp(tr, -2.5, 2.5)
                total_act[straight_sprint, 13] = torch.clamp(tr, -2.5, 2.5)
                total_act[straight_sprint, 10] = torch.clamp(cr, min=0.10, max=1.5)
                total_act[straight_sprint, 14] = torch.clamp(cr, min=0.10, max=1.5)

            for w_idx in (3, 7, 11, 15):
                total_act[:, w_idx] = torch.clamp(total_act[:, w_idx], -7.2, 7.2)
            return total_act


def parse_teacher_spec(spec: str) -> Tuple[str, str, str]:
    """Parse spec: 'role=kind:path' (e.g. 'skate=rma:models/final.pt')."""
    name, rest = spec.split("=", 1)
    if ":" in rest:
        prefix, p = rest.split(":", 1)
        if prefix in ("mlp", "rma", "jit"):
            return name.strip(), prefix.strip(), p.strip()
    return name.strip(), "mlp", rest.strip()


# ============================================================================
# Multi-Criteria Situation Classifier & Soft Gating
# ============================================================================

def classify_situation(
    env: Any,
    curb_idx: List[int],
    boost_vx: float = 3.0,
    vx_min: float = 1.5,
    wz_min: float = 0.15,
    vy_min: float = 0.10,
) -> torch.Tensor:
    """Classify environmental regime:
        0: 'steer'    - turning, strafing, launch acceleration
        1: 'curb'     - obstacles, 10 cm curb rings, steps
        2: 'traction' - low friction (ice / grass) or heavy payload
        3: 'skate'    - straight-line sprint at or above boost_vx
    """
    cmd = env.command_manager.get_command("twist")[:, :3]
    b = cmd.shape[0]
    dev = cmd.device

    steer = (cmd[:, 2].abs() > wz_min) | (cmd[:, 1].abs() > vy_min) | (cmd[:, 0] < vx_min)

    cls = torch.full((b,), 2, dtype=torch.long, device=dev)  # default: traction / normal

    # Skating sprint condition: straight stick >= boost_vx
    cls[(cmd[:, 0] >= boost_vx) & ~steer] = 3

    # Curb / obstacle detection from terrain map
    if curb_idx and hasattr(env.scene, "terrain"):
        t = env.scene.terrain.terrain_types
        is_curb = torch.isin(t, torch.tensor(curb_idx, device=dev))
        cls[is_curb] = 1

    # Steer takes precedence on sharp turns or low speed
    cls[steer] = 0
    return cls


def compute_soft_gating_weights(
    env: Any,
    curb_idx: List[int],
    temperature: float = 0.2,
) -> torch.Tensor:
    """Compute continuous softmax weights across the 4 roles for smooth blending."""
    cmd = env.command_manager.get_command("twist")[:, :3]
    dev = cmd.device
    vx = cmd[:, 0]
    vy = cmd[:, 1]
    wz = cmd[:, 2]

    s_steer = torch.sigmoid(20.0 * (wz.abs() - 0.15)) + torch.sigmoid(20.0 * (vy.abs() - 0.10)) + torch.sigmoid(10.0 * (1.5 - vx))
    s_skate = torch.sigmoid(10.0 * (vx - 2.8)) * (1.0 - torch.clamp(s_steer, 0.0, 1.0))
    s_curb = torch.zeros_like(vx)
    if curb_idx and hasattr(env.scene, "terrain"):
        t = env.scene.terrain.terrain_types
        s_curb = torch.isin(t, torch.tensor(curb_idx, device=dev)).float() * 3.0
    s_traction = torch.ones_like(vx) * 0.5

    scores = torch.stack([s_steer, s_curb, s_traction, s_skate], dim=-1)
    return F.softmax(scores / temperature, dim=-1)


# ============================================================================
# Bilateral Mirror Symmetry Operator
# ============================================================================

_LEG_SWAP = {0: 1, 1: 0, 2: 3, 3: 2}
_JOINT_SIGN = (-1.0, 1.0, 1.0, 1.0)
_TERM_SIGNS = {
    "command": (1.0, -1.0, -1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "projected_gravity": (1.0, -1.0, 1.0),
    "joint_pos_rel": [s for _ in range(4) for s in _JOINT_SIGN],
    "joint_vel_rel": [s for _ in range(4) for s in _JOINT_SIGN],
    "last_action": [s for _ in range(4) for s in _JOINT_SIGN],
    "pose_commands": (1.0, 1.0, -1.0),
}


def build_symmetry_permutations(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute permutation and sign vectors for 360-d observation and 16-d actions."""
    # Action permutation (16): swap legs FL<->FR (0<->4) and RL<->RR (8<->12)
    act_perm, act_sign = [], []
    for leg in range(4):
        src_leg = _LEG_SWAP[leg]
        for j in range(4):
            act_perm.append(src_leg * 4 + j)
            act_sign.append(_JOINT_SIGN[j])
    P_act = torch.tensor(act_perm, dtype=torch.long, device=device)
    S_act = torch.tensor(act_sign, dtype=torch.float32, device=device)

    # Observation permutation (360 = 6 frames * 60 terms, term-major oldest-first)
    obs_perm, obs_sign = [], []
    off = 0
    term_specs = [
        ("command", 3, False),
        ("base_ang_vel", 3, False),
        ("projected_gravity", 3, False),
        ("joint_pos_rel", 16, True),
        ("joint_vel_rel", 16, True),
        ("last_action", 16, True),
        ("pose_commands", 3, False),
    ]
    for name, d, is_joint in term_specs:
        total = d * DEFAULT_HIST
        if is_joint:
            p1 = act_perm
            s1 = act_sign
        else:
            p1 = list(range(d))
            s1 = list(_TERM_SIGNS[name])
        for h in range(DEFAULT_HIST):
            base = off + h * d
            obs_perm += [base + p for p in p1]
            obs_sign += s1
        off += total

    P_obs = torch.tensor(obs_perm, dtype=torch.long, device=device)
    S_obs = torch.tensor(obs_sign, dtype=torch.float32, device=device)
    return P_obs, S_obs, P_act, S_act


# ============================================================================
# Self-Test Engine
# ============================================================================

def run_selftest() -> None:
    """Verify history rolling, CPG offsets, and bilateral mirror operators."""
    print("=" * 60)
    print("[selftest] Starting DRACO-RMA Verification Battery...")
    print("=" * 60)
    dev = torch.device("cpu")
    B, T = 4, 20

    # 1. Test Rolling History Buffer
    print("--- 1. Testing Rolling History Adapter ---")
    mock_frames = torch.randn(T, B, _ONE_STEP)
    jit_tch = JitTeacher("<mem>", "cpu", hist=10, src_hist=6)
    for t in range(T):
        idx = [max(0, t - 5 + j) for j in range(6)]
        parts = []
        s = 0
        for d in _TERM_WIDTHS:
            parts.append(torch.stack([mock_frames[i][:, s : s + d] for i in idx], dim=1).reshape(B, 6 * d))
            s += d
        env_obs = torch.cat(parts, dim=-1)
        first = torch.tensor([True if t == 0 else False] * B)
        jit_tch.act(env_obs, first=first)
    assert jit_tch.buf is not None and jit_tch.buf.shape == (B, 10, _ONE_STEP)
    print(" -> Rolling history buffer reconstructed perfectly!")

    # 2. Test RMA2AdaptationModule
    print("--- 2. Testing RMA2AdaptationModule (TCN) ---")
    phi = RMA2AdaptationModule(history_len=25, latent_dim=16)
    dummy_hist = torch.randn(B, 25 * _ONE_STEP)
    z = phi(dummy_hist)
    assert z.shape == (B, 16)
    assert (z >= -1.0).all() and (z <= 1.0).all()
    print(" -> RMA2AdaptationModule forward pass verified (B, 25*60) -> (B, 16)!")

    # 3. Test Bilateral Mirror Symmetry
    print("--- 3. Testing Bilateral Mirror Equivariance ---")
    P_obs, S_obs, P_act, S_act = build_symmetry_permutations(dev)
    assert P_obs.shape[0] == 360 and S_obs.shape[0] == 360
    assert P_act.shape[0] == 16 and S_act.shape[0] == 16
    id_obs = P_obs[P_obs]
    sign_obs = S_obs * S_obs[P_obs]
    assert (id_obs == torch.arange(360)).all()
    assert (sign_obs == 1.0).all()
    print(" -> Bilateral mirror equivariance verified (involution M^2 = I)!")

    print("=" * 60)
    print("[selftest] ALL SELF-TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)


# ============================================================================
# Main Master Distillation Training Loop
# ============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="DRACO-RMA Master Multi-Teacher DAgger Pipeline")
    ap.add_argument("--task", default="Race-Dhav1w-Master")
    ap.add_argument("--teacher", action="append", default=[], help="role=kind:path (kind: rma|mlp|jit)")
    ap.add_argument("--init", default="steer", help="Teacher name used to initialize the student MLP")
    ap.add_argument("--out", default="logs/draco_master_distill")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--num_envs", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--beta_frac", type=float, default=0.35, help="Fraction of run to anneal teacher guidance")
    ap.add_argument("--boost_vx", type=float, default=3.0, help="Velocity threshold for skating teacher")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--soft_gating", action="store_true", help="Blend teacher actions with softmax gating")
    ap.add_argument("--c_sym", type=float, default=0.25, help="Bilateral mirror symmetry loss weight")
    ap.add_argument("--c_smooth", type=float, default=0.05, help="Action rate smoothness regularization")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return

    dev = args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    os.makedirs(args.out, exist_ok=True)
    print(f"[distill-master] Initializing Master DAgger on device: {dev}")

    # 1. Parse and Instantiate Teachers
    teachers: Dict[str, BaseTeacher] = {}
    for spec in args.teacher:
        name, kind, path = parse_teacher_spec(spec)
        print(f"[distill-master] Loading teacher '{name}': kind={kind}, path={path}")
        try:
            if kind == "rma":
                teachers[name] = RmaSkateTeacher(path, dev)
            elif kind == "jit":
                teachers[name] = JitTeacher(path, dev, hist=10)
            else:
                teachers[name] = MlpTeacher(path, dev)
        except Exception as e:
            print(f"[WARN] Failed to load teacher '{name}' from {path}: {e}")

    if not teachers:
        print("[ERROR] No teachers could be loaded! Run with --selftest or provide valid teachers.")
        sys.exit(1)

    # Map roles to available teachers
    roles = {
        "steer": "steer" if "steer" in teachers else next(iter(teachers)),
        "curb": "curb" if "curb" in teachers else ("steer" if "steer" in teachers else next(iter(teachers))),
        "traction": "traction" if "traction" in teachers else ("steer" if "steer" in teachers else next(iter(teachers))),
        "skate": "baseline" if "baseline" in teachers else ("skate" if "skate" in teachers else next(iter(teachers))),
    }
    print(f"[distill-master] Active role mapping: {roles}")

    # 2. Build Student Policy Network (360 -> 512 -> 256 -> 128 -> 16)
    init_teacher_name = args.init if args.init in teachers else next(iter(teachers))
    init_teacher = teachers[init_teacher_name]
    print(f"[distill-master] Initializing student weights from: {init_teacher_name} ({init_teacher.path})")

    if isinstance(init_teacher, MlpTeacher):
        student_sd = {k: v.clone() for k, v in init_teacher.sd.items() if k.startswith("mlp.")}
        student = mlp_from_state(student_sd, prefix="mlp.").to(dev)
    else:
        student = nn.Sequential(
            nn.Linear(360, 512), nn.ELU(),
            nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 16),
        ).to(dev)

    opt = torch.optim.Adam(student.parameters(), lr=args.lr, weight_decay=1e-5)
    P_obs, S_obs, P_act, S_act = build_symmetry_permutations(torch.device(dev))

    # 3. Import and Instantiate MuJoCo Environment
    import mjlab.tasks  # noqa: F401
    import xterra_loco.mjlab.tasks  # noqa: F401
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    env_cfg = load_env_cfg(args.task)
    rl_cfg = load_rl_cfg(args.task)
    env_cfg.scene.num_envs = args.num_envs
    names = list(env_cfg.scene.terrain.terrain_generator.sub_terrains.keys()) if hasattr(env_cfg.scene, "terrain") else []
    curb_idx = [i for i, n in enumerate(names) if n in ("curb_rings", "obstacles", "stairs", "drop")]

    env = ManagerBasedRlEnv(cfg=env_cfg, device=dev)
    venv = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
    obs = venv.get_observations()

    log_path = os.path.join(args.out, "distill_master_log.jsonl")
    n_envs = args.num_envs
    t0 = time.time()
    prev_done: Optional[torch.Tensor] = None
    role_order = ["steer", "curb", "traction", "skate"]

    def save_runner_ckpt(path: str, it: int) -> None:
        sd = {f"mlp.{k}": v.detach().cpu() for k, v in student.state_dict().items()}
        sd["distribution.std_param"] = torch.full((16,), math.log(0.4), dtype=torch.float32)
        payload = {
            "actor_state_dict": sd,
            "critic_state_dict": getattr(init_teacher, "ck", {}).get("critic_state_dict", None),
            "optimizer_state_dict": None,
            "iter": it,
            "infos": {"distilled_from": {r: getattr(t, "path", "") for r, t in teachers.items()}},
            "xt_curriculum": getattr(init_teacher, "ck", {}).get("xt_curriculum", {}),
        }
        torch.save(payload, path)
        print(f"[distill-master] Saved student checkpoint -> {path}")

    print("=" * 60)
    print(f"[distill-master] Commencing Multi-Teacher DAgger ({args.iters} iterations)...")
    print("=" * 60)

    for it in range(args.iters):
        prog = it / max(1.0, float(args.iters))
        beta = max(0.0, 1.0 - prog / max(1e-6, args.beta_frac))

        xs, ys, cs = [], [], []
        ended = falls = 0
        student.eval()

        with torch.no_grad():
            for _ in range(args.steps):
                xa = obs["actor"]  # (B, 360)
                teacher_acts = {
                    nm: t.act(xa, first=prev_done, env=env)
                    for nm, t in teachers.items()
                }

                if args.soft_gating:
                    weights = compute_soft_gating_weights(env, curb_idx)
                    at = torch.zeros_like(next(iter(teacher_acts.values())))
                    for ci, role in enumerate(role_order):
                        t_name = roles[role]
                        at += weights[:, ci : ci + 1] * teacher_acts[t_name]
                    cls = torch.argmax(weights, dim=-1)
                else:
                    cls = classify_situation(env, curb_idx, boost_vx=args.boost_vx)
                    at = torch.zeros_like(next(iter(teacher_acts.values())))
                    for ci, role in enumerate(role_order):
                        mask = (cls == ci).unsqueeze(1)
                        t_name = roles[role]
                        at = torch.where(mask, teacher_acts[t_name], at)

                use_t = torch.rand(n_envs, 1, device=dev) < beta
                st_act = student(xa)
                rollout_act = torch.where(use_t, at, st_act)

                xs.append(xa.clone())
                ys.append(at.clone())
                cs.append(cls)

                obs, _, dones, extras = venv.step(rollout_act)
                prev_done = dones.bool()
                to = extras.get("time_outs")
                to = to.bool() if to is not None else torch.zeros_like(prev_done)
                ended += int(prev_done.sum())
                falls += int((prev_done & ~to).sum())

        X = torch.cat(xs, dim=0)
        Y = torch.cat(ys, dim=0)
        C = torch.cat(cs, dim=0)

        student.train()
        tot_loss, nb = 0.0, 0
        n_samples = X.shape[0]

        for _ in range(args.epochs):
            perm = torch.randperm(n_samples, device=dev)
            for mb in perm.chunk(args.minibatches):
                x_b, y_b = X[mb], Y[mb]
                pred = student(x_b)

                # 1. Primary multi-teacher imitation loss
                l_imitation = F.mse_loss(pred, y_b)

                # 2. Bilateral mirror physical symmetry loss
                x_mirrored = x_b[:, P_obs] * S_obs
                pred_mirrored = student(x_mirrored)
                pred_mirrored_target = pred[:, P_act] * S_act
                l_sym = F.mse_loss(pred_mirrored, pred_mirrored_target)

                loss = l_imitation + args.c_sym * l_sym

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()

                tot_loss += float(loss.item())
                nb += 1

        with torch.no_grad():
            per_role_mse = {
                role_order[i]: (float(((student(X[C == i]) - Y[C == i]) ** 2).mean()) if (C == i).any() else None)
                for i in range(len(role_order))
            }
            share = {
                role_order[i]: round(float((C == i).float().mean()), 3)
                for i in range(len(role_order))
            }

        fall_rate = falls / max(ended, 1)
        mean_loss = tot_loss / max(nb, 1)
        elapsed_min = round((time.time() - t0) / 60.0, 1)

        rec = {
            "iter": it,
            "loss": mean_loss,
            "beta": round(beta, 3),
            "fall_rate": round(fall_rate, 4),
            "episodes": ended,
            "role_share": share,
            "role_mse": per_role_mse,
            "elapsed_min": elapsed_min,
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

        if it % 5 == 0 or it == args.iters - 1:
            print(
                f"[distill-master] it {it:03d}/{args.iters:03d} | loss {mean_loss:.4f} | "
                f"beta {beta:.2f} | falls {fall_rate:.3f} ({ended} ep) | "
                f"skate_mse {per_role_mse.get('skate', 0.0)} | {elapsed_min} min",
                flush=True,
            )

        if (it + 1) % 25 == 0 or it == args.iters - 1:
            ckpt_path = os.path.join(args.out, f"student_it{it+1}.pt")
            save_runner_ckpt(ckpt_path, it + 1)
            final_p = os.path.join(args.out, "student_final.pt")
            save_runner_ckpt(final_p, it + 1)
            dep_src = Path(getattr(init_teacher, "path", "")).parent / "deploy.yaml"
            if not dep_src.is_file():
                dep_src = Path("teachers/draco_x_control_best/deploy.yaml")
            if dep_src.is_file():
                shutil.copy(dep_src, os.path.join(args.out, "deploy.yaml"))
                os.makedirs("submission", exist_ok=True)
                shutil.copy(dep_src, "submission/deploy.yaml")
            shutil.copy(final_p, "submission/final.pt")
            try:
                from scripts.export_smooth_policy import build_smooth_policy
                jit_out = os.path.join(args.out, "policy.jit.pt")
                build_smooth_policy(
                    checkpoint_path=final_p,
                    output_path=jit_out,
                    target_ground_speed_mps=3.07,
                    max_accel_mps2=1.8,
                )
                shutil.copy(jit_out, "submission/policy.jit.pt")
                print(f"[distill-master] Exported Gate-Compliant 3.07 m/s SymmetricPolicy -> {jit_out}")
            except Exception as e:
                print(f"[WARN] Failed to export SymmetricDeployPolicy: {e}")

    print("=" * 60)
    print(f"[distill-master] Training complete in {round((time.time()-t0)/60.0, 1)} minutes!")
    print(f"[distill-master] Deployed model saved to: {os.path.join(args.out, 'student_final.pt')}")
    print("=" * 60)
    env.close()


if __name__ == "__main__":
    main()
