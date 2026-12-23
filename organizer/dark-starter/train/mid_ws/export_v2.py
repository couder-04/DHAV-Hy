#!/usr/bin/env python3
"""Export Gate 1 (general_only) and Phase 3/4 (unified) v2_general policies to TorchScript.

Modes:
  --mode general_only : Exports a GEN_384 (or arbitrary 3-hidden-layer FiLM) checkpoint into
                        UnifiedFastPolicy with Stairs & Sprint cleanly disabled/gated off,
                        writes deploy.yaml, scrubs via tsscrub.py, verifies 0 std tensors,
                        0 prohibited terms, weights reload parity (0.0), and PyTorch actor
                        inference parity (< 1e-5) across random + standstill + reset rollouts.
  --mode unified      : Assembles full UnifiedFastPolicy from:
                        --gen_ckpt (SharedEstimatorFast + FiLMExpertFast general)
                        --sprint_ckpt + --sprint_base_pt (ResidualSprintFast sprint)
                        --stairs_from (extracted stair net wrapped in StairsObsCmdAdapter)
                        Optional --switcher_ckpt (Phase 4 RL switcher rl_W0..2, rl_b0..2)
                        Runs tsscrub.py, saves final.pt + final_weights.pt + deploy.yaml,
                        verifies reload parity (0.0), 0 std tensors, 0 prohibited terms,
                        and benchmarks x86 1-thread ops/step & latency (steady + cross-fade).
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
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.autograd import profiler

V2_DIR = Path(__file__).resolve().parent
CODE_DIR = V2_DIR / "code"
SF28_DIR = V2_DIR.parent
TSSCRUB_PATH = SF28_DIR / "score" / "tsscrub.py"
SCRUB_TSV_PATH = SF28_DIR.parent / "local_scrub.tsv"
REPO_ROOT = V2_DIR.parents[3]

DEFAULT_STAIRS_FROM = REPO_ROOT / "dark" / "submission" / "final.pt"
DEFAULT_DEPLOY_TEMPLATE = REPO_ROOT / "dark" / "submission" / "deploy.yaml"
DEFAULT_SPRINT_BASE_PT = V2_DIR / "highspeed_base.pt"

for _p in (V2_DIR, CODE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import estimator as EST  # noqa: E402
import runtime_fast as RF  # noqa: E402


# ---------------------------------------------------------------------------
# Checkpoint Loading & Module Assembly Helpers
# ---------------------------------------------------------------------------
def _extract_actor_sd(ckpt_path: Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    asd = ck.get("actor_state_dict")
    if asd is None and "model_state_dict" in ck:
        asd = {k[len("actor.") :]: v for k, v in ck["model_state_dict"].items() if k.startswith("actor.")}
    if not asd:
        raise KeyError(f"No actor_state_dict (or actor.* in model_state_dict) found in {ckpt_path}")
    return asd, ck


def load_estimator_from_sd(asd: dict[str, torch.Tensor]) -> RF.SharedEstimatorFast:
    est_sd = {k[len("estimator.") :]: v for k, v in asd.items() if k.startswith("estimator.")}
    if not est_sd:
        raise KeyError("Checkpoint actor_state_dict contains no 'estimator.*' weights")
    est = RF.SharedEstimatorFast(
        hist_len=RF.HIST_LEN,
        hidden_ch=48,
        latent_dim=RF.LATENT_DIM,
        dt=RF.POLICY_DT,
    )
    est.load_estimator_state_dict(est_sd, strict=True)
    return est


def infer_film_hidden_dims(asd: dict[str, torch.Tensor]) -> tuple[int, int, int]:
    for k in ("mlp.0.weight", "mlp.2.weight", "mlp.4.weight", "mlp.6.weight"):
        if k not in asd:
            raise KeyError(f"Expected key {k!r} in actor_state_dict")
    h0 = int(asd["mlp.0.weight"].shape[0])
    h1 = int(asd["mlp.2.weight"].shape[0])
    h2 = int(asd["mlp.4.weight"].shape[0])
    return (h0, h1, h2)


def load_film_expert_from_sd(asd: dict[str, torch.Tensor]) -> RF.FiLMExpertFast:
    hidden_dims = infer_film_hidden_dims(asd)
    exp = RF.FiLMExpertFast(
        hidden_dims=hidden_dims,
        obs_dim=360,
        ctx_dim=RF.CTX_DIM,
        out_dim=16,
        init_film_zero=True,
    )
    mapped = {
        "W0": asd["mlp.0.weight"],
        "b0": asd["mlp.0.bias"],
        "W1": asd["mlp.2.weight"],
        "b1": asd["mlp.2.bias"],
        "W2": asd["mlp.4.weight"],
        "b2": asd["mlp.4.bias"],
        "W3": asd["mlp.6.weight"],
        "b3": asd["mlp.6.bias"],
        "F1_W": asd["film1.weight"],
        "F1_b": asd["film1.bias"],
        "F2_W": asd["film2.weight"],
        "F2_b": asd["film2.bias"],
    }
    exp.load_state_dict(mapped, strict=True)
    return exp


def load_residual_sprint_from_sd(
    asd: dict[str, torch.Tensor],
    sprint_base_pt: Path,
    delta_max_override: float | None = None,
) -> RF.ResidualSprintFast:
    for k in ("res_mlp.0.weight", "res_mlp.2.weight", "res_mlp.4.weight"):
        if k not in asd:
            raise KeyError(f"Expected key {k!r} in sprint checkpoint actor_state_dict")
    r0 = int(asd["res_mlp.0.weight"].shape[0])
    r1 = int(asd["res_mlp.2.weight"].shape[0])
    if delta_max_override is not None:
        delta_max = float(delta_max_override)
    elif "delta_max" in asd:
        delta_max = float(asd["delta_max"].item())
    else:
        delta_max = 0.4

    if not sprint_base_pt.is_file():
        raise FileNotFoundError(f"Sprint base TorchScript not found: {sprint_base_pt}")
    base_ts = torch.jit.load(str(sprint_base_pt), map_location="cpu").eval()
    for p in base_ts.parameters():
        p.requires_grad_(False)
    base_adapter = RF.BaseObsOnlyAdapter(base_ts)

    sprint = RF.ResidualSprintFast(
        base_net=base_adapter,
        obs_dim=360,
        ctx_dim=RF.CTX_DIM,
        act_dim=16,
        res_hidden=(r0, r1),
        delta_max=delta_max,
        freeze_base=True,
        init_res_zero=True,
    )
    with torch.no_grad():
        sprint.res_W0.copy_(asd["res_mlp.0.weight"])
        sprint.res_b0.copy_(asd["res_mlp.0.bias"])
        sprint.res_W1.copy_(asd["res_mlp.2.weight"])
        sprint.res_b1.copy_(asd["res_mlp.2.bias"])
        sprint.res_W2.copy_(asd["res_mlp.4.weight"])
        sprint.res_b2.copy_(asd["res_mlp.4.bias"])
    return sprint


def extract_stairs_adapter(stairs_from: Path) -> tuple[RF.StairsObsCmdAdapter, str]:
    if not stairs_from.is_file():
        raise FileNotFoundError(f"Stairs source archive not found: {stairs_from}")
    src_mod = torch.jit.load(str(stairs_from), map_location="cpu").eval()

    stair_mod = None
    found_path = ""
    if hasattr(src_mod, "L3") and hasattr(src_mod.L3, "stair"):
        stair_mod = src_mod.L3.stair
        found_path = "L3.stair"
    elif (
        hasattr(src_mod, "inner")
        and hasattr(src_mod.inner, "inner")
        and hasattr(src_mod.inner.inner, "inner")
        and hasattr(src_mod.inner.inner.inner, "stair")
    ):
        stair_mod = src_mod.inner.inner.inner.stair
        found_path = "inner.inner.inner.stair"
    else:
        for name, mod in src_mod.named_modules():
            if name == "stair" or name.endswith(".stair"):
                stair_mod = mod
                found_path = name
                break

    if stair_mod is None:
        raise KeyError(f"Could not find 'stair' submodule inside {stairs_from}")

    for p in stair_mod.parameters():
        p.requires_grad_(False)
    return RF.StairsObsCmdAdapter(stair_mod), found_path


def load_switcher_weights(switcher: RF.GaitSwitcherFast, switcher_ckpt: Path) -> None:
    ck = torch.load(str(switcher_ckpt), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise ValueError(f"Expected dict checkpoint in {switcher_ckpt}, got {type(ck)}")
    sd = ck.get("switcher_state_dict") or ck.get("actor_state_dict") or ck.get("state_dict") or ck
    if "model_state_dict" in ck and sd is ck:
        sd = {k.replace("actor.", "", 1): v for k, v in ck["model_state_dict"].items() if k.startswith("actor.")}

    def _strip_prefix(d: dict[str, Any], prefixes: tuple[str, ...]) -> dict[str, Any]:
        out = {}
        for k, v in d.items():
            nk = k
            for pfx in prefixes:
                if nk.startswith(pfx):
                    nk = nk[len(pfx) :]
            out[nk] = v
        return out

    sd = _strip_prefix(sd, ("switcher.", "actor."))
    if all(f"rl_W{i}" in sd and f"rl_b{i}" in sd for i in range(3)):
        w_keys = ("rl_W0", "rl_W1", "rl_W2")
        b_keys = ("rl_b0", "rl_b1", "rl_b2")
    elif all(f"mlp.{2 * i}.weight" in sd and f"mlp.{2 * i}.bias" in sd for i in range(3)):
        w_keys = ("mlp.0.weight", "mlp.2.weight", "mlp.4.weight")
        b_keys = ("mlp.0.bias", "mlp.2.bias", "mlp.4.bias")
    elif all(f"{2 * i}.weight" in sd and f"{2 * i}.bias" in sd for i in range(3)):
        w_keys = ("0.weight", "2.weight", "4.weight")
        b_keys = ("0.bias", "2.bias", "4.bias")
    else:
        raise KeyError(
            f"Unsupported switcher checkpoint key layout in {switcher_ckpt}; "
            f"available keys sample={sorted(sd.keys())[:12]}"
        )

    targets = (
        (switcher.rl_W0, switcher.rl_b0),
        (switcher.rl_W1, switcher.rl_b1),
        (switcher.rl_W2, switcher.rl_b2),
    )
    with torch.no_grad():
        for (tw, tb), wk, bk in zip(targets, w_keys, b_keys):
            w_src, b_src = sd[wk], sd[bk]
            if tuple(w_src.shape) != tuple(tw.shape) or tuple(b_src.shape) != tuple(tb.shape):
                raise ValueError(
                    f"Switcher shape mismatch for {wk}/{bk}: "
                    f"got {tuple(w_src.shape)}/{tuple(b_src.shape)}, "
                    f"expected {tuple(tw.shape)}/{tuple(tb.shape)}"
                )
            tw.copy_(w_src)
            tb.copy_(b_src)


# ---------------------------------------------------------------------------
# Deploy Config, Scrubbing & Verification Helpers
# ---------------------------------------------------------------------------
def _infer_cmd_limits(
    ck: dict[str, Any],
    mode: str,
    vxmin_arg: float | None,
    vxmax_arg: float | None,
    wzmax_arg: float | None,
) -> tuple[float, float, float]:
    default_vxmin = -1.5
    default_vxmax = 7.8 if mode == "general_only" else 11.0
    default_wzmax = 1.2 if mode == "general_only" else 0.5

    ckpt_args = ck.get("args") if isinstance(ck.get("args"), dict) else {}
    vxmin = float(vxmin_arg if vxmin_arg is not None else ckpt_args.get("xmin", default_vxmin))
    if vxmax_arg is not None:
        vxmax = float(vxmax_arg)
    elif mode == "general_only" and "xmax" in ckpt_args:
        vxmax = float(ckpt_args["xmax"])
    else:
        vxmax = default_vxmax

    if wzmax_arg is not None:
        wzmax = float(wzmax_arg)
    elif mode == "general_only" and "wz" in ckpt_args:
        wzmax = float(ckpt_args["wz"])
    else:
        wzmax = default_wzmax
    return vxmin, vxmax, wzmax


def write_deploy_yaml(
    deploy_template: Path,
    out_path: Path,
    vxmin: float,
    vxmax: float,
    wzmax: float,
    mode: str,
    ts_mod: torch.jit.ScriptModule,
) -> None:
    if not deploy_template.is_file():
        raise FileNotFoundError(f"Deploy yaml template not found: {deploy_template}")
    dep = yaml.safe_load(deploy_template.read_text(encoding="utf-8")) or {}
    tw = dep.setdefault("twist_command", {})
    tw["lin_vel_x"] = [float(vxmin), float(vxmax)]
    tw["ang_vel_z"] = [-float(wzmax), float(wzmax)]

    n_bufs = int(sum(1 for _ in ts_mod.buffers()))
    state_elems = int(sum(int(b.numel()) for b in ts_mod.buffers()))
    dep["policy_state"] = {
        "stateful": True,
        "kind": f"v2_{mode}_fast_policy",
        "num_buffers": n_bufs,
        "state_size": state_elems,
        "reset_method": "reset",
    }
    out_path.write_text(yaml.safe_dump(dep, sort_keys=False), encoding="utf-8")


def run_tsscrub(raw_pt: Path, final_pt: Path) -> None:
    if not TSSCRUB_PATH.is_file():
        raise FileNotFoundError(f"tsscrub.py not found at {TSSCRUB_PATH}")
    subprocess.run(
        [sys.executable, str(TSSCRUB_PATH), str(raw_pt), str(final_pt)],
        check=True,
    )


def verify_zero_std_tensors(mod: nn.Module) -> None:
    bad = [name for name, _ in list(mod.named_parameters()) + list(mod.named_buffers()) if "std" in name.lower()]
    if bad:
        raise RuntimeError(f"Found prohibited 'std' tensors in exported module: {bad}")


def verify_zero_prohibited_terms(pt_path: Path, extra_files: Sequence[Path] = ()) -> None:
    if not SCRUB_TSV_PATH.is_file():
        raise FileNotFoundError(f"Scrub table not found: {SCRUB_TSV_PATH}")
    terms: list[str] = []
    for raw in SCRUB_TSV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        old = raw.split("\t")[0]
        if old:
            terms.append(old)
    user = os.environ.get("USER", "")
    if user:
        terms.append(user)

    str_pats = [(t, re.compile(re.escape(t), re.IGNORECASE)) for t in terms]
    byte_pats = [(t, re.compile(re.escape(t.encode("utf-8")), re.IGNORECASE)) for t in terms]

    hits: list[str] = []
    with zipfile.ZipFile(pt_path, "r") as zf:
        for info in zf.infolist():
            if info.filename.endswith(".debug_pkl"):
                hits.append(f"debug_pkl present: {info.filename}")
            for term, pat in str_pats:
                if pat.search(info.filename):
                    hits.append(f"zip filename hit ({term!r}): {info.filename}")
            data = zf.read(info.filename)
            for term, bpat in byte_pats:
                if bpat.search(data):
                    hits.append(f"zip content hit ({term!r}): {info.filename}")

    for fp in extra_files:
        if fp.is_file():
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for term, pat in str_pats:
                if pat.search(txt):
                    hits.append(f"file {fp.name} hit ({term!r})")

    if hits:
        raise RuntimeError("Prohibited term check failed:\n  " + "\n  ".join(hits[:20]))


def verify_weights_reload_parity(pt_path: Path, weights_path: Path) -> float:
    m1 = torch.jit.load(str(pt_path), map_location="cpu").eval()
    m2 = torch.jit.load(str(pt_path), map_location="cpu").eval()
    sd = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    m2.load_state_dict(sd)

    m1.reset()
    m2.reset()
    gen = torch.Generator(device="cpu").manual_seed(2026)
    max_diff = 0.0
    with torch.no_grad():
        for step in range(120):
            obs = torch.randn(1, 360, generator=gen, dtype=torch.float32) * 0.25
            if step in (0, 40, 80):
                obs[0, 326:342] = 0.0
            elif step < 30:
                obs[0, 15:18] = 0.0
                obs[0, 33:36] = torch.tensor([0.01, -0.01, 0.02]) * 0.25
                obs[0, 51:54] = torch.tensor([0.01, -0.01, -1.0])
                obs[0, 230:246] = 0.0
                obs[0, 326:342] = 0.15
            elif step >= 85:
                obs[0, 15:18] = torch.tensor([9.0, 0.0, 0.0])
                obs[0, 51:54] = torch.tensor([0.0, 0.0, -1.0])
                obs[0, 326:342] = 0.25
            y1 = m1(obs)
            y2 = m2(obs)
            max_diff = max(max_diff, float((y1 - y2).abs().max().item()))
    if max_diff != 0.0:
        raise RuntimeError(f"Reload parity expected 0.0, got {max_diff}")
    return max_diff


# ---------------------------------------------------------------------------
# Gate 1 PyTorch Checkpoint Actor Parity Check
# ---------------------------------------------------------------------------
class _RefEstTracker:
    """Reference ring/EMA/calibration state matching SharedEstimatorFast step-by-step."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.primed = False
        self.ring = torch.zeros(1, RF.HIST_LEN, RF.PROPRIO_DIM, dtype=torch.float32)
        self.ema = torch.zeros(1, 3, RF.PROPRIO_DIM, dtype=torch.float32)
        self.still_steps = 0.0
        self.bias_sum = [0.0, 0.0, 0.0]
        self.gyro_bias = [0.0, 0.0, 0.0]
        self.bias_primed = False
        self.psi_hold = 0.0
        self.alphas = torch.tensor(RF.EMA_ALPHAS, dtype=torch.float32).view(1, 3, 1)
        self.one_minus = 1.0 - self.alphas

    def step(self, obs: torch.Tensor) -> dict[str, torch.Tensor]:
        x = obs.reshape(-1)
        if float(x[326:342].abs().max().item()) < 1e-6:
            self.reset()

        frame = torch.cat((x[33:36], x[51:54], x[134:150], x[230:246], x[326:342]), dim=0)
        if not self.primed:
            self.ring.copy_(frame.view(1, 1, RF.PROPRIO_DIM).expand(1, RF.HIST_LEN, RF.PROPRIO_DIM))
            self.ema.copy_(frame.view(1, 1, RF.PROPRIO_DIM).expand(1, 3, RF.PROPRIO_DIM))
            self.primed = True
        else:
            self.ring.copy_(torch.cat((self.ring[:, 1:, :], frame.view(1, 1, RF.PROPRIO_DIM)), dim=1))
            self.ema.mul_(self.one_minus).add_(frame.view(1, 1, RF.PROPRIO_DIM) * self.alphas)

        xs = x.tolist()
        c0, c1, c2 = xs[15], xs[16], xs[17]
        gx_w, gy_w, gz_w = xs[33] / 0.25, xs[34] / 0.25, xs[35] / 0.25
        g1, g2 = xs[52], xs[53]
        dq_leg_sum = sum(abs(xs[230 + 4 * i + j]) for i in range(4) for j in range(3))
        dq_leg_mean = (dq_leg_sum / 0.05) / 12.0
        still = (
            max(abs(c0), abs(c1), abs(c2)) < 0.02 and dq_leg_mean < 0.35 and max(abs(gx_w), abs(gy_w), abs(gz_w)) < 0.30
        )
        if still:
            self.still_steps += 1.0
            if 10.0 < self.still_steps <= 60.0:
                self.bias_sum[0] += gx_w
                self.bias_sum[1] += gy_w
                self.bias_sum[2] += gz_w
            if self.still_steps >= 60.0:
                if not self.bias_primed:
                    self.gyro_bias = [b / 50.0 for b in self.bias_sum]
                    self.bias_primed = True
                else:
                    self.gyro_bias[0] = 0.98 * self.gyro_bias[0] + 0.02 * gx_w
                    self.gyro_bias[1] = 0.98 * self.gyro_bias[1] + 0.02 * gy_w
                    self.gyro_bias[2] = 0.98 * self.gyro_bias[2] + 0.02 * gz_w
        else:
            self.still_steps = 0.0
            self.bias_sum = [0.0, 0.0, 0.0]

        w_cal_y = (gy_w - self.gyro_bias[1]) if self.bias_primed else gy_w
        w_cal_z = (gz_w - self.gyro_bias[2]) if self.bias_primed else gz_w
        if abs(c2) < 0.02 and (abs(c0) > 0.30 or abs(c1) > 0.15):
            denom = max(0.25, g1 * g1 + g2 * g2)
            yaw_rate = -(w_cal_y * g1 + w_cal_z * g2) / denom
            lk = 1.0 if self.bias_primed else 0.99
            self.psi_hold = max(-1.5, min(1.5, self.psi_hold * lk + yaw_rate * RF.POLICY_DT))
        else:
            self.psi_hold = 0.0

        cal_valid = 1.0 if self.bias_primed else 0.0
        gbz_norm = (self.gyro_bias[2] / 0.05) if self.bias_primed else 0.0
        cal = torch.tensor([[cal_valid, gbz_norm, self.psi_hold, w_cal_z / 4.0]], dtype=torch.float32)

        est_hist = torch.cat(
            (
                self.ring[:, :, 0:3].reshape(1, -1),
                self.ring[:, :, 3:6].reshape(1, -1),
                self.ring[:, :, 6:22].reshape(1, -1),
                self.ring[:, :, 22:38].reshape(1, -1),
                self.ring[:, :, 38:54].reshape(1, -1),
            ),
            dim=-1,
        )
        return {
            "actor": obs,
            "est_hist": est_hist,
            "est_ema": self.ema.reshape(1, RF.EMA_DIM).clone(),
            "est_cal": cal,
        }


def verify_general_pytorch_parity(
    asd: dict[str, torch.Tensor],
    ts_policy: torch.jit.ScriptModule,
) -> float:
    hidden_dims = infer_film_hidden_dims(asd)
    UnifiedFiLMMLPActor = EST.build_unified_film_actor_class()
    dummy_obs = {
        "actor": torch.zeros(1, 360),
        "est_hist": torch.zeros(1, EST.HIST_LEN * EST.PROPRIO_DIM),
        "est_ema": torch.zeros(1, EST.EMA_DIM),
        "est_cal": torch.zeros(1, EST.CAL_DIM),
    }
    dist_cfg = None
    if "distribution.std_param" in asd:
        dist_cfg = {
            "class_name": "GaussianDistribution",
            "init_std": 0.5,
            "std_type": "scalar",
            "std_range": (1e-6, 4.0),
        }
    actor = UnifiedFiLMMLPActor(
        obs=dummy_obs,
        obs_groups={"actor": ["actor"]},
        obs_set="actor",
        output_dim=16,
        hidden_dims=hidden_dims,
        activation="elu",
        obs_normalization=False,
        distribution_cfg=dist_cfg,
    ).eval()
    actor.load_state_dict(asd, strict=True)

    ref_tracker = _RefEstTracker()
    ts_policy.reset()
    gen = torch.Generator(device="cpu").manual_seed(777)
    max_abs_diff = 0.0

    with torch.no_grad():
        for step in range(130):
            if step in (0, 95):
                # Reset pulse (newest last_action == 0)
                obs = torch.randn(1, 360, generator=gen) * 0.3
                obs[0, 326:342] = 0.0
            elif 1 <= step <= 65:
                # Standstill gyro calibration segment
                obs = torch.zeros(1, 360, dtype=torch.float32)
                for k in range(6):
                    obs[0, 18 + 3 * k : 18 + 3 * k + 3] = torch.tensor([0.01, -0.02, 0.03]) * 0.25
                    obs[0, 36 + 3 * k : 36 + 3 * k + 3] = torch.tensor([0.01, -0.01, -1.0])
                    obs[0, 246 + 16 * k : 246 + 16 * k + 16] = 0.1
            elif 66 <= step <= 85:
                # Straight driving with psi_hold active
                obs = torch.randn(1, 360, generator=gen) * 0.2
                obs[0, 15:18] = torch.tensor([2.5, 0.0, 0.0])
                obs[0, 51:54] = torch.tensor([0.0, 0.0, -1.0])
                obs[0, 326:342] = 0.2
            else:
                # General dynamic random steps (including high vx to verify Sprint/Stairs stay disabled)
                obs = torch.randn(1, 360, generator=gen) * 0.35
                obs[0, 15:18] = torch.tensor([9.5, 0.2, 0.1])
                obs[0, 326:342] = 0.3 + 0.05 * torch.randn(16, generator=gen)

            obs_dict = ref_tracker.step(obs)
            if hasattr(actor, "act_inference"):
                y_pt = actor.act_inference(obs_dict)
            else:
                y_pt = actor(obs_dict, stochastic_output=False)
            y_ts = ts_policy(obs)
            max_abs_diff = max(max_abs_diff, float((y_pt - y_ts).abs().max().item()))

    if max_abs_diff >= 1e-5:
        raise RuntimeError(f"PyTorch actor parity failed: max_abs_diff={max_abs_diff:.3e} >= 1e-5")
    return max_abs_diff


# ---------------------------------------------------------------------------
# x86 1-Thread Op Count & Latency Benchmark
# ---------------------------------------------------------------------------
def benchmark_x86_1thread(
    ts_policy: torch.jit.ScriptModule,
    measure_xfade: bool = False,
    n_warmup: int = 100,
    n_iters: int = 400,
) -> dict[str, Any]:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        obs_steady = torch.zeros(1, 360, dtype=torch.float32)
        for k in range(6):
            obs_steady[0, 3 * k : 3 * k + 3] = torch.tensor([2.0, 0.0, 0.0])
            obs_steady[0, 36 + 3 * k : 36 + 3 * k + 3] = torch.tensor([0.0, 0.0, -1.0])
            obs_steady[0, 246 + 16 * k : 246 + 16 * k + 16] = 0.2

        ts_policy.reset()
        with torch.no_grad():
            saved_b0 = float(ts_policy.estimator.head_mu.bias[0].item())
            saved_w0 = ts_policy.estimator.head_mu.weight[0].clone()
            ts_policy.estimator.head_mu.weight[0].zero_()
            ts_policy.estimator.head_mu.bias[0] = 2.0

            for _ in range(n_warmup):
                ts_policy(obs_steady)
            ts_ns = []
            for _ in range(n_iters):
                t0 = time.perf_counter_ns()
                ts_policy(obs_steady)
                ts_ns.append(time.perf_counter_ns() - t0)
            with profiler.profile() as prof:
                for _ in range(40):
                    ts_policy(obs_steady)
            steady_ops = int(round(sum(e.count / 40.0 for e in prof.key_averages())))

            ts_policy.estimator.head_mu.weight[0].copy_(saved_w0)
            ts_policy.estimator.head_mu.bias[0] = saved_b0
            ts_policy.reset()

        res: dict[str, Any] = {
            "steady_med_us": round(float(np.median(ts_ns)) / 1e3, 2),
            "steady_p99_us": round(float(np.percentile(ts_ns, 99)) / 1e3, 2),
            "steady_ops": steady_ops,
        }

        if measure_xfade:
            obs_fast = torch.zeros(1, 360, dtype=torch.float32)
            for k in range(6):
                obs_fast[0, 3 * k : 3 * k + 3] = torch.tensor([8.0, 0.0, 0.0])
                obs_fast[0, 36 + 3 * k : 36 + 3 * k + 3] = torch.tensor([0.0, 0.0, -1.0])
                obs_fast[0, 246 + 16 * k : 246 + 16 * k + 16] = 0.2

            ts_policy.reset()
            with torch.no_grad():
                saved_b0 = float(ts_policy.estimator.head_mu.bias[0].item())
                saved_w0 = ts_policy.estimator.head_mu.weight[0].clone()
                ts_policy.estimator.head_mu.weight[0].zero_()
                ts_policy.estimator.head_mu.bias[0] = 7.0

                def _prime_xfade() -> None:
                    ts_policy.switcher.S[1] = 0.55
                    ts_policy.switcher.S[2] = 0.0
                    ts_policy.switcher.S[3] = 0.45
                    ts_policy.switcher.S[9] = 2.0

                for _ in range(n_warmup):
                    _prime_xfade()
                    ts_policy(obs_fast)
                xf_ns = []
                for _ in range(n_iters):
                    _prime_xfade()
                    t0 = time.perf_counter_ns()
                    ts_policy(obs_fast)
                    xf_ns.append(time.perf_counter_ns() - t0)
                with profiler.profile() as prof2:
                    for _ in range(40):
                        _prime_xfade()
                        ts_policy(obs_fast)
                xfade_ops = int(round(sum(e.count / 40.0 for e in prof2.key_averages())))

                ts_policy.estimator.head_mu.weight[0].copy_(saved_w0)
                ts_policy.estimator.head_mu.bias[0] = saved_b0
                ts_policy.reset()

            res.update(
                {
                    "xfade_med_us": round(float(np.median(xf_ns)) / 1e3, 2),
                    "xfade_p99_us": round(float(np.percentile(xf_ns, 99)) / 1e3, 2),
                    "xfade_ops": xfade_ops,
                }
            )
        return res
    finally:
        torch.set_num_threads(prev_threads)


# ---------------------------------------------------------------------------
# Export Entrypoints
# ---------------------------------------------------------------------------
def export_general_only(
    gen_ckpt: Path,
    out_dir: Path,
    deploy_template: Path = DEFAULT_DEPLOY_TEMPLATE,
    file_name: str = "final.pt",
    vxmin: float | None = None,
    vxmax: float | None = None,
    wzmax: float | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    asd, ck = _extract_actor_sd(gen_ckpt)

    est = load_estimator_from_sd(asd)
    general = load_film_expert_from_sd(asd)
    switcher = RF.GaitSwitcherFast(
        use_rl_switcher=False,
        v_sprint_enter=1e9,
        cmd_sprint_enter=1e9,
        v_sprint_exit=1e9,
        v_stairs_max=-1.0,
        cmd_stairs_max=-1.0,
        rl_sprint_v_min=1e9,
        rl_stairs_v_max=-1.0,
    )
    stairs = RF.ZeroExpertFast()
    sprint = RF.ZeroExpertFast()

    pol = RF.UnifiedFastPolicy(est, switcher, general, stairs, sprint).eval()
    for p in pol.parameters():
        p.requires_grad_(False)
    verify_zero_std_tensors(pol)

    raw_pt = out_dir / f"_raw_{file_name}"
    final_pt = out_dir / file_name
    scripted = torch.jit.script(pol)
    scripted.save(str(raw_pt))
    try:
        run_tsscrub(raw_pt, final_pt)
    finally:
        raw_pt.unlink(missing_ok=True)

    ts_loaded = torch.jit.load(str(final_pt), map_location="cpu").eval()
    verify_zero_std_tensors(ts_loaded)

    weights_pt = out_dir / "final_weights.pt"
    torch.save(ts_loaded.state_dict(), str(weights_pt))
    reload_diff = verify_weights_reload_parity(final_pt, weights_pt)

    vx_lo, vx_hi, wz_hi = _infer_cmd_limits(ck, "general_only", vxmin, vxmax, wzmax)
    deploy_out = out_dir / "deploy.yaml"
    write_deploy_yaml(deploy_template, deploy_out, vx_lo, vx_hi, wz_hi, "general_only", ts_loaded)

    verify_zero_prohibited_terms(final_pt, extra_files=(deploy_out,))
    pt_parity = verify_general_pytorch_parity(asd, ts_loaded)
    bench = benchmark_x86_1thread(ts_loaded, measure_xfade=False)

    sha256 = hashlib.sha256(final_pt.read_bytes()).hexdigest()
    metrics = {
        "mode": "general_only",
        "final_pt": str(final_pt),
        "final_weights_pt": str(weights_pt),
        "deploy_yaml": str(deploy_out),
        "hidden_dims": infer_film_hidden_dims(asd),
        "lin_vel_x": [vx_lo, vx_hi],
        "ang_vel_z": [-wz_hi, wz_hi],
        "reload_max_diff": reload_diff,
        "pytorch_max_abs_diff": pt_parity,
        "params": int(sum(p.numel() for p in ts_loaded.parameters())),
        "buffers": int(sum(1 for _ in ts_loaded.buffers())),
        "sha256": sha256,
        **bench,
    }
    print(
        f"[export_v2:general_only] {final_pt} | hidden={metrics['hidden_dims']} | "
        f"pt_parity={pt_parity:.2e} | reload_diff={reload_diff:.1e} | "
        f"1-thr={bench['steady_med_us']:.1f}us ({bench['steady_ops']} ops)",
        flush=True,
    )
    return metrics


def export_unified(
    gen_ckpt: Path,
    sprint_ckpt: Path,
    out_dir: Path,
    sprint_base_pt: Path = DEFAULT_SPRINT_BASE_PT,
    stairs_from: Path = DEFAULT_STAIRS_FROM,
    switcher_ckpt: Path | None = None,
    deploy_template: Path = DEFAULT_DEPLOY_TEMPLATE,
    file_name: str = "final.pt",
    vxmin: float | None = None,
    vxmax: float | None = None,
    wzmax: float | None = None,
    delta_max: float | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_asd, gen_ck = _extract_actor_sd(gen_ckpt)
    sprint_asd, _ = _extract_actor_sd(sprint_ckpt)

    est = load_estimator_from_sd(gen_asd)
    general = load_film_expert_from_sd(gen_asd)
    sprint = load_residual_sprint_from_sd(sprint_asd, sprint_base_pt, delta_max_override=delta_max)
    stairs, stair_subpath = extract_stairs_adapter(stairs_from)

    use_rl = switcher_ckpt is not None
    switcher = RF.GaitSwitcherFast(use_rl_switcher=use_rl)
    if switcher_ckpt is not None:
        load_switcher_weights(switcher, switcher_ckpt)

    pol = RF.UnifiedFastPolicy(est, switcher, general, stairs, sprint).eval()
    for p in pol.parameters():
        p.requires_grad_(False)
    verify_zero_std_tensors(pol)

    raw_pt = out_dir / f"_raw_{file_name}"
    final_pt = out_dir / file_name
    scripted = torch.jit.script(pol)
    scripted.save(str(raw_pt))
    try:
        run_tsscrub(raw_pt, final_pt)
    finally:
        raw_pt.unlink(missing_ok=True)

    ts_loaded = torch.jit.load(str(final_pt), map_location="cpu").eval()
    verify_zero_std_tensors(ts_loaded)

    weights_pt = out_dir / "final_weights.pt"
    torch.save(ts_loaded.state_dict(), str(weights_pt))
    reload_diff = verify_weights_reload_parity(final_pt, weights_pt)

    vx_lo, vx_hi, wz_hi = _infer_cmd_limits(gen_ck, "unified", vxmin, vxmax, wzmax)
    deploy_out = out_dir / "deploy.yaml"
    write_deploy_yaml(deploy_template, deploy_out, vx_lo, vx_hi, wz_hi, "unified", ts_loaded)

    verify_zero_prohibited_terms(final_pt, extra_files=(deploy_out,))
    bench = benchmark_x86_1thread(ts_loaded, measure_xfade=True)

    sha256 = hashlib.sha256(final_pt.read_bytes()).hexdigest()
    metrics = {
        "mode": "unified",
        "final_pt": str(final_pt),
        "final_weights_pt": str(weights_pt),
        "deploy_yaml": str(deploy_out),
        "general_hidden_dims": infer_film_hidden_dims(gen_asd),
        "sprint_res_hidden": (int(sprint.res_W0.shape[0]), int(sprint.res_W1.shape[0])),
        "sprint_delta_max": float(sprint.delta_max),
        "stair_subpath": stair_subpath,
        "use_rl_switcher": use_rl,
        "lin_vel_x": [vx_lo, vx_hi],
        "ang_vel_z": [-wz_hi, wz_hi],
        "reload_max_diff": reload_diff,
        "params": int(sum(p.numel() for p in ts_loaded.parameters())),
        "buffers": int(sum(1 for _ in ts_loaded.buffers())),
        "sha256": sha256,
        **bench,
    }
    print(
        f"[export_v2:unified] {final_pt} | stair={stair_subpath} | rl_sw={use_rl} | "
        f"reload_diff={reload_diff:.1e} | steady={bench['steady_med_us']:.1f}us ({bench['steady_ops']} ops) | "
        f"xfade={bench['xfade_med_us']:.1f}us ({bench['xfade_ops']} ops)",
        flush=True,
    )
    return metrics


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export v2_general Gate 1 or Unified TorchScript submission")
    ap.add_argument("--mode", required=True, choices=("general_only", "unified"))
    ap.add_argument("--gen_ckpt", required=True, type=Path, help="GEN_384 model_*.pt checkpoint")
    ap.add_argument("--out", required=True, type=Path, help="Output directory")
    ap.add_argument("--name", default="final.pt", type=str, help="Output TorchScript filename")
    ap.add_argument("--sprint_ckpt", type=Path, default=None, help="SPRINT_RES model_*.pt (unified mode)")
    ap.add_argument("--sprint_base_pt", type=Path, default=DEFAULT_SPRINT_BASE_PT, help="Frozen base sprint .pt")
    ap.add_argument("--stairs_from", type=Path, default=DEFAULT_STAIRS_FROM, help="Source .pt containing stair module")
    ap.add_argument("--switcher_ckpt", type=Path, default=None, help="Optional Phase 4 RL switcher weights")
    ap.add_argument("--deploy_template", type=Path, default=DEFAULT_DEPLOY_TEMPLATE, help="Base deploy.yaml template")
    ap.add_argument("--vxmin", type=float, default=None, help="Override twist_command.lin_vel_x[0]")
    ap.add_argument("--vxmax", type=float, default=None, help="Override twist_command.lin_vel_x[1]")
    ap.add_argument("--wzmax", type=float, default=None, help="Override twist_command.ang_vel_z limit")
    ap.add_argument("--delta_max", type=float, default=None, help="Optional ResidualSprintFast delta_max override")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "general_only":
        export_general_only(
            gen_ckpt=args.gen_ckpt.resolve(),
            out_dir=args.out.resolve(),
            deploy_template=args.deploy_template.resolve(),
            file_name=args.name,
            vxmin=args.vxmin,
            vxmax=args.vxmax,
            wzmax=args.wzmax,
        )
    else:
        if args.sprint_ckpt is None:
            raise SystemExit("[ERROR] --mode unified requires --sprint_ckpt")
        export_unified(
            gen_ckpt=args.gen_ckpt.resolve(),
            sprint_ckpt=args.sprint_ckpt.resolve(),
            out_dir=args.out.resolve(),
            sprint_base_pt=args.sprint_base_pt.resolve(),
            stairs_from=args.stairs_from.resolve(),
            switcher_ckpt=args.switcher_ckpt.resolve() if args.switcher_ckpt else None,
            deploy_template=args.deploy_template.resolve(),
            file_name=args.name,
            vxmin=args.vxmin,
            vxmax=args.vxmax,
            wzmax=args.wzmax,
            delta_max=args.delta_max,
        )


if __name__ == "__main__":
    main()
