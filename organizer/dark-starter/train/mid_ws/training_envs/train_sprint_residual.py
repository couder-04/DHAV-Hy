#!/usr/bin/env python3
"""Phase 2 Residual S2R Sprint Trainer.

Wraps train_sf.py with:
  1. Frozen TorchScript base sprint policy (``--sprint_base_pt`` / ``SPRINT_BASE_PT``).
  2. Online ``MultiScaleEstimator`` + compact bounded residual head ``pi_res``:
       ``delta_a = clip(pi_res(obs360, ctx_46, a_base), -delta_max, +delta_max)``
       ``a_sprint = a_base + delta_a``
     with zero-initialized final layer so initial behavior matches ``a_base`` exactly.
  3. Optional frozen ``General`` handoff policy (``--handoff_gen_pt`` / ``HANDOFF_GEN_PT``):
     accelerates from rest to ``vx >= handoff_vx`` and cross-fades ``w: 0 -> 1`` over
     randomized ``8..18`` steps into ``a_base + delta_a``.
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

SF_TRAIN_DIR = Path(__file__).resolve().parent
if str(SF_TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(SF_TRAIN_DIR))

import estimator as EST  # noqa: E402


def _parse_int_tuple(spec: str, min_len: int = 1) -> tuple[int, ...]:
    vals = tuple(int(x.strip()) for x in spec.split(",") if x.strip())
    if len(vals) < min_len or any(v <= 0 for v in vals):
        raise ValueError(f"Expected >= {min_len} positive ints, got {spec!r}")
    return vals


def _make_activation(name: str) -> nn.Module:
    key = name.strip().lower()
    if key == "elu":
        return nn.ELU()
    if key == "relu":
        return nn.ReLU()
    if key == "tanh":
        return nn.Tanh()
    if key in ("silu", "swish"):
        return nn.SiLU()
    raise ValueError(f"Unsupported activation {name!r}")


def build_res_mlp(
    in_dim: int,
    out_dim: int,
    hidden_dims: tuple[int, ...] = (256, 128),
    activation: str = "elu",
) -> nn.Sequential:
    """Build residual MLP with zero-initialized output layer so delta_a == 0 at step 0."""
    layers: list[nn.Module] = []
    cur = int(in_dim)
    for h in hidden_dims:
        layers.append(nn.Linear(cur, int(h)))
        layers.append(_make_activation(activation))
        cur = int(h)
    head = nn.Linear(cur, int(out_dim))
    nn.init.zeros_(head.weight)
    nn.init.zeros_(head.bias)
    layers.append(head)
    return nn.Sequential(*layers)


def compute_ramped_delta_max(step: int, max_iter: int, delta_start: float, delta_end: float) -> float:
    """Linearly ramp delta_max across [0, max_iter] when delta_end >= 0, else return delta_start."""
    if float(delta_end) < 0.0:
        return float(delta_start)
    frac = min(1.0, max(0.0, float(step) / float(max(int(max_iter), 1))))
    return float(delta_start) + (float(delta_end) - float(delta_start)) * frac


def compute_residual_clip_metrics(delta: torch.Tensor, delta_max: float) -> tuple[float, float]:
    """Return (res_clip_frac, res_abs_mean) for a residual tensor and current delta_max."""
    d_abs = delta.detach().abs()
    thresh = 0.99 * max(float(delta_max), 1e-8)
    return float((d_abs >= thresh).float().mean().item()), float(d_abs.mean().item())


def run_with_frozen_params(fn, params: list[nn.Parameter], freeze: bool):
    """Execute ``fn()`` with ``params`` temporarily frozen (for critic warmup)."""
    if freeze:
        for p in params:
            p.requires_grad_(False)
    try:
        return fn()
    finally:
        if freeze:
            for p in params:
                p.requires_grad_(True)


def make_compute_with_base(orig_compute, pi_base_cpu, pi_gen_cpu=None, handoff_prob: float = 0.0):
    """Wrap ObservationManager.compute so stateful pi_base/pi_gen run once per fresh step."""

    def compute_with_base(self, update_history: bool = False):
        was_cached = (not update_history) and (self._obs_buffer is not None)
        obs_dict = orig_compute(self, update_history=update_history)
        if was_cached and getattr(self, "_sf_res_has_base_cache", False):
            return obs_dict
        if "actor" in obs_dict and "base_action" in obs_dict:
            x_a = obs_dict["actor"]
            pb = getattr(self._env, "_sf_res_pi_base", None)
            if pb is None:
                pb = copy.deepcopy(pi_base_cpu).to(x_a.device).eval()
                self._env._sf_res_pi_base = pb
            with torch.no_grad():
                obs_dict["base_action"] = pb(x_a).detach()
            if pi_gen_cpu is not None and handoff_prob > 0.0:
                pg = getattr(self._env, "_sf_res_pi_gen", None)
                if pg is None:
                    pg = copy.deepcopy(pi_gen_cpu).to(x_a.device).eval()
                    self._env._sf_res_pi_gen = pg
                with torch.no_grad():
                    self._env._sf_res_last_gen_act = pg(x_a).detach()
            self._sf_res_has_base_cache = True
        return obs_dict

    return compute_with_base


def extract_estimator_state_dict(ckpt_obj: Any) -> dict[str, torch.Tensor]:
    """Extract MultiScaleEstimator weights from a PyTorch checkpoint or TorchScript state dict."""
    if isinstance(ckpt_obj, dict):
        for container_key in ("estimator_state_dict",):
            if isinstance(ckpt_obj.get(container_key), dict):
                return dict(ckpt_obj[container_key])
        sd = None
        for key in ("actor_state_dict", "model_state_dict"):
            if isinstance(ckpt_obj.get(key), dict):
                sd = ckpt_obj[key]
                break
        if sd is None:
            sd = ckpt_obj
    else:
        raise TypeError(f"Unsupported checkpoint type for estimator extraction: {type(ckpt_obj)!r}")

    est_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not isinstance(k, str) or not torch.is_tensor(v):
            continue
        if k.startswith("estimator."):
            est_sd[k[len("estimator.") :]] = v
        elif k.startswith("actor.estimator."):
            est_sd[k[len("actor.estimator.") :]] = v
    if not est_sd:
        raise RuntimeError("No 'estimator.*' weights found in provided General checkpoint/policy")
    return est_sd


def load_estimator_weights(
    estimator: nn.Module,
    ckpt_path: str | None = None,
    jit_module: nn.Module | None = None,
    device: str | torch.device = "cpu",
) -> int:
    """Load SharedEstimator weights from a PyTorch GEN_384 checkpoint (preferred) or TorchScript policy."""
    if ckpt_path:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        est_sd = extract_estimator_state_dict(ck)
    elif jit_module is not None:
        est_sd = extract_estimator_state_dict(jit_module.state_dict())
    else:
        raise ValueError("load_estimator_weights requires ckpt_path or jit_module")
    est_sd = {k: v.to(device=device) for k, v in est_sd.items()}
    estimator.load_state_dict(est_sd, strict=True)
    return len(est_sd)


class HandoffBlender:
    """Manages per-env coupled General -> Sprint handoff, cross-fade (8..18 steps), and optional downshift."""

    def __init__(
        self,
        num_envs: int,
        device: str | torch.device,
        handoff_prob: float = 0.5,
        handoff_vx: float = 6.5,
        fade_range: tuple[int, int] = (8, 18),
        max_handoff_steps: int = 150,
        downshift_prob: float = 0.0,
        downshift_vx: float | None = None,
        downshift_cruise_range: tuple[int, int] = (40, 120),
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.handoff_prob = max(0.0, min(1.0, float(handoff_prob)))
        self.handoff_vx = float(handoff_vx)
        self.fade_lo = max(1, int(fade_range[0]))
        self.fade_hi = max(self.fade_lo, int(fade_range[1]))
        self.max_handoff_steps = max(1, int(max_handoff_steps))
        self.downshift_prob = max(0.0, min(1.0, float(downshift_prob)))
        self.downshift_vx = max(0.0, self.handoff_vx - 1.2) if downshift_vx is None else float(downshift_vx)
        self.cruise_lo = max(1, int(downshift_cruise_range[0]))
        self.cruise_hi = max(self.cruise_lo, int(downshift_cruise_range[1]))

        self.in_handoff = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.fading = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.fade_steps = torch.full((self.num_envs,), self.fade_lo, dtype=torch.long, device=self.device)
        self.fade_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.weight = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)

        self.downshift_armed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.downshifting = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.cruise_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.cruise_target = torch.full((self.num_envs,), self.cruise_lo, dtype=torch.long, device=self.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        elif env_ids.dtype == torch.bool:
            ids = env_ids.nonzero(as_tuple=False).squeeze(-1)
        else:
            ids = env_ids.to(device=self.device, dtype=torch.long)
        if ids.numel() == 0:
            return
        use_ho = torch.rand(ids.numel(), device=self.device) < self.handoff_prob
        self.in_handoff[ids] = use_ho
        self.fading[ids] = False
        self.fade_step[ids] = 0
        self.fade_steps[ids] = torch.randint(
            self.fade_lo, self.fade_hi + 1, (ids.numel(),), device=self.device, dtype=torch.long
        )
        self.weight[ids] = torch.where(
            use_ho, torch.zeros(ids.numel(), device=self.device), torch.ones(ids.numel(), device=self.device)
        )

        if self.downshift_prob > 0.0:
            use_ds = use_ho & (torch.rand(ids.numel(), device=self.device) < self.downshift_prob)
        else:
            use_ds = torch.zeros(ids.numel(), dtype=torch.bool, device=self.device)
        self.downshift_armed[ids] = use_ds
        self.downshifting[ids] = False
        self.cruise_step[ids] = 0
        self.cruise_target[ids] = torch.randint(
            self.cruise_lo, self.cruise_hi + 1, (ids.numel(),), device=self.device, dtype=torch.long
        )

    def step_weights(self, vx: torch.Tensor, ep_len: torch.Tensor) -> torch.Tensor:
        """Advance handoff state by 1 policy step and return blend weight ``w in [0, 1]`` of shape ``(B, 1)``."""
        rst = ep_len == 0
        if rst.any():
            self.reset(rst)

        wait_trigger = self.in_handoff & (~self.fading)
        if wait_trigger.any():
            trig = wait_trigger & (ep_len > 0) & ((vx >= self.handoff_vx) | (ep_len >= self.max_handoff_steps))
            if trig.any():
                self.fading[trig] = True
                self.fade_step[trig] = 0

        just_done = torch.zeros_like(self.fading)
        if self.fading.any():
            self.fade_step[self.fading] += 1
            w_fade = self.fade_step[self.fading].float() / self.fade_steps[self.fading].float().clamp(min=1.0)
            self.weight[self.fading] = torch.clamp(w_fade, 0.0, 1.0)
            just_done = self.fading & (self.fade_step >= self.fade_steps)
            if just_done.any():
                self.weight[just_done] = 1.0
                self.fading[just_done] = False
                self.in_handoff[just_done] = False
                self.cruise_step[just_done] = 0

        cruising = self.downshift_armed & (~self.in_handoff) & (~self.downshifting) & (~just_done)
        if cruising.any():
            self.cruise_step[cruising] += 1
            trig_ds = cruising & (
                (self.cruise_step >= self.cruise_target) | ((self.cruise_step >= 10) & (vx < self.downshift_vx))
            )
            if trig_ds.any():
                self.downshifting[trig_ds] = True
                self.downshift_armed[trig_ds] = False
                self.fade_step[trig_ds] = 0
                self.fade_steps[trig_ds] = torch.randint(
                    self.fade_lo, self.fade_hi + 1, (int(trig_ds.sum().item()),), device=self.device, dtype=torch.long
                )

        if self.downshifting.any():
            self.fade_step[self.downshifting] += 1
            w_down = 1.0 - self.fade_step[self.downshifting].float() / self.fade_steps[self.downshifting].float().clamp(
                min=1.0
            )
            self.weight[self.downshifting] = torch.clamp(w_down, 0.0, 1.0)
            done_ds = self.downshifting & (self.fade_step >= self.fade_steps)
            if done_ds.any():
                self.weight[done_ds] = 0.0
                self.downshifting[done_ds] = False

        return self.weight.unsqueeze(1)

    @staticmethod
    def blend(a_gen: torch.Tensor, a_sprint: torch.Tensor, weight_col: torch.Tensor) -> torch.Tensor:
        return (1.0 - weight_col) * a_gen + weight_col * a_sprint


def build_sprint_residual_actor_class():
    """Return ``SprintResidualActor`` subclassing ``rsl_rl.models.MLPModel``."""
    from rsl_rl.models import MLPModel

    class SprintResidualActor(MLPModel):
        """Frozen ``pi_base`` + online ``MultiScaleEstimator`` + zero-init bounded residual ``pi_res``."""

        def __init__(
            self,
            obs,
            obs_groups: dict[str, list[str]],
            obs_set: str,
            output_dim: int,
            pi_base: nn.Module,
            res_hidden_dims: tuple[int, ...] = (256, 128),
            delta_max: float = 0.35,
            est_detach_rl: bool = True,
            freeze_est: bool = False,
            activation: str = "elu",
            obs_normalization: bool = False,
            distribution_cfg: dict | None = None,
            **kwargs,
        ) -> None:
            del kwargs
            super().__init__(
                obs=obs,
                obs_groups=obs_groups,
                obs_set=obs_set,
                output_dim=output_dim,
                hidden_dims=res_hidden_dims,
                activation=activation,
                obs_normalization=obs_normalization,
                distribution_cfg=distribution_cfg,
            )
            # Remove unused base MLP from MLPModel so only res_mlp + estimator + distribution exist.
            if hasattr(self, "mlp"):
                del self.mlp

            self.pi_base = pi_base
            self.pi_base.eval()
            for p in self.pi_base.parameters():
                p.requires_grad_(False)

            self.estimator = EST.MultiScaleEstimator(hist_len=EST.HIST_LEN, hidden_ch=48, latent_dim=EST.LATENT_DIM)
            self.freeze_est: bool = bool(freeze_est)
            if self.freeze_est:
                self.estimator.eval()
                for p in self.estimator.parameters():
                    p.requires_grad_(False)
            res_in_dim = int(self.obs_dim) + int(EST.CTX_DIM) + int(output_dim)
            self.res_mlp = build_res_mlp(
                in_dim=res_in_dim,
                out_dim=int(output_dim),
                hidden_dims=tuple(res_hidden_dims),
                activation=activation,
            )
            self.register_buffer("delta_max", torch.tensor(float(delta_max), dtype=torch.float32))
            self.est_detach_rl: bool = bool(est_detach_rl) or self.freeze_est

        def train(self, mode: bool = True):
            super().train(mode)
            self.pi_base.eval()
            if self.freeze_est:
                self.estimator.eval()
            return self

        def compute_context(self, obs: Any, batch_size: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
            if "est_hist" not in obs:
                return torch.zeros((batch_size, EST.CTX_DIM), dtype=dtype, device=device)
            hist = EST.unpack_est_hist(obs["est_hist"], EST.HIST_LEN)
            ema = obs["est_ema"] if "est_ema" in obs else EST.fallback_ema_from_hist(hist)
            cal = (
                obs["est_cal"]
                if "est_cal" in obs
                else torch.zeros((batch_size, EST.CAL_DIM), dtype=dtype, device=device)
            )
            mu_raw, log_std, z_lat = self.estimator(hist, ema)
            mu_p = mu_raw.clone()
            mu_p[:, 3:7] = torch.sigmoid(mu_raw[:, 3:7])
            sigma = torch.exp(torch.clamp(log_std, EST.LOG_STD_MIN, EST.LOG_STD_MAX))
            if self.est_detach_rl:
                return torch.cat((mu_p.detach(), sigma.detach(), z_lat.detach(), cal), dim=-1)
            return torch.cat((mu_p.detach(), sigma.detach(), z_lat, cal), dim=-1)

        def compute_base_action(self, obs: Any, obs360: torch.Tensor) -> torch.Tensor:
            if "base_action" in obs:
                return obs["base_action"].detach()
            with torch.no_grad():
                return self.pi_base(obs360).detach()

        def compute_residual(self, obs360: torch.Tensor, ctx: torch.Tensor, a_base: torch.Tensor) -> torch.Tensor:
            res_in = torch.cat((obs360, ctx, a_base), dim=-1)
            delta = self.res_mlp(res_in)
            return torch.clamp(delta, -self.delta_max, self.delta_max)

        def compute_action_mean(self, obs: Any) -> torch.Tensor:
            obs360 = self.get_latent(obs)
            ctx = self.compute_context(obs, obs360.shape[0], obs360.dtype, obs360.device)
            a_base = self.compute_base_action(obs, obs360)
            delta_a = self.compute_residual(obs360, ctx, a_base)
            return a_base + delta_a

        def forward(self, obs, masks=None, hidden_state=None, stochastic_output: bool = False):
            del hidden_state
            if masks is not None and not self.is_recurrent:
                from rsl_rl.utils import unpad_trajectories

                obs = unpad_trajectories(obs, masks)
            mean_action = self.compute_action_mean(obs)
            if self.distribution is not None:
                if stochastic_output:
                    self.distribution.update(mean_action)
                    return self.distribution.sample()
                return self.distribution.deterministic_output(mean_action)
            return mean_action

    return SprintResidualActor


def _build_residual_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--sprint_base_pt", type=str, default=os.environ.get("SPRINT_BASE_PT", ""))
    ap.add_argument("--handoff_gen_pt", type=str, default=os.environ.get("HANDOFF_GEN_PT", ""))
    ap.add_argument("--handoff_gen_ckpt", type=str, default=os.environ.get("HANDOFF_GEN_CKPT", ""))
    ap.add_argument("--handoff_load_est", action="store_true")
    ap.add_argument("--handoff_freeze_est", action="store_true")
    ap.add_argument("--handoff_prob", type=float, default=-1.0)
    ap.add_argument("--handoff_downshift_p", type=float, default=0.0)
    ap.add_argument("--handoff_vx", type=float, default=6.5)
    ap.add_argument("--handoff_fade_range", type=str, default="8,18")
    ap.add_argument("--handoff_max_steps", type=int, default=150)
    ap.add_argument("--res_hidden", type=str, default="256,128")
    ap.add_argument("--delta_max", type=float, default=0.35)
    ap.add_argument("--delta_max_end", type=float, default=-1.0)
    ap.add_argument("--res_std", type=float, default=0.20)
    ap.add_argument("--res_sym_w", type=float, default=0.5)
    return ap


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


def main() -> None:
    res_ap = _build_residual_arg_parser()
    RES, REST = res_ap.parse_known_args()
    # Residual trainer drives its own symmetry loss and estimator, so suppress smooth9's mlp sym_loss.
    REST = _strip_arg_flag(REST, "--sym_loss") + ["--sym_loss", "0.0"]
    sys.argv = [sys.argv[0]] + REST

    base_pt = str(RES.sprint_base_pt).strip()
    if not base_pt or not os.path.isfile(base_pt):
        raise SystemExit(f"[ERROR] --sprint_base_pt (or SPRINT_BASE_PT) not found: {base_pt!r}")

    handoff_pt = str(RES.handoff_gen_pt).strip()
    if handoff_pt and not os.path.isfile(handoff_pt):
        raise SystemExit(f"[ERROR] --handoff_gen_pt (or HANDOFF_GEN_PT) not found: {handoff_pt!r}")

    handoff_ckpt = str(RES.handoff_gen_ckpt).strip()
    if handoff_ckpt and not os.path.isfile(handoff_ckpt):
        raise SystemExit(f"[ERROR] --handoff_gen_ckpt (or HANDOFF_GEN_CKPT) not found: {handoff_ckpt!r}")

    if bool(RES.handoff_load_est) and not handoff_ckpt and not handoff_pt:
        raise SystemExit("[ERROR] --handoff_load_est requires --handoff_gen_ckpt or --handoff_gen_pt")

    res_hidden = _parse_int_tuple(RES.res_hidden, min_len=1)
    fade_range = _parse_int_tuple(RES.handoff_fade_range, min_len=2)
    handoff_prob = float(RES.handoff_prob) if float(RES.handoff_prob) >= 0.0 else (0.5 if handoff_pt else 0.0)
    downshift_p = max(0.0, min(1.0, float(RES.handoff_downshift_p)))
    delta_max_start = float(RES.delta_max)
    delta_max_end = float(RES.delta_max_end)
    load_est = bool(RES.handoff_load_est)
    freeze_est = bool(RES.handoff_freeze_est)

    import train_sf as TSF  # noqa: E402

    # Force TSF.SF.unified off so TSF does not swap in UnifiedFiLMMLPActor; we install estimator groups + SprintResidualActor.
    TSF.SF.unified = False

    pi_base_cpu = torch.jit.load(base_pt, map_location="cpu").eval()
    for p in pi_base_cpu.parameters():
        p.requires_grad_(False)

    pi_gen_cpu = None
    if handoff_pt:
        pi_gen_cpu = torch.jit.load(handoff_pt, map_location="cpu").eval()
        for p in pi_gen_cpu.parameters():
            p.requires_grad_(False)

    orig_sf_patch = TSF.patched_run_train

    def patched_residual_train(orig):
        def after_sf(task_id, cfg, log_dir):
            from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationManager, ObservationTermCfg
            from rsl_rl.algorithms import PPO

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
            env_cfg.observations["est_targets"] = ObservationGroupCfg(
                terms={"phys_targets": ObservationTermCfg(func=EST.build_est_targets, clip=(-100.0, 100.0))},
                concatenate_terms=True,
                enable_corruption=False,
            )
            if "critic" in env_cfg.observations and "up50_priv_targets" not in env_cfg.observations["critic"].terms:
                env_cfg.observations["critic"].terms["up50_priv_targets"] = ObservationTermCfg(
                    func=EST.build_est_targets,
                    clip=(-100.0, 100.0),
                )

            # Dummy term replaced post-actor by ObservationManager.compute so base_action sees exact actor obs360.
            def _zero_base_action(env) -> torch.Tensor:
                return torch.zeros((env.num_envs, 16), device=env.device, dtype=torch.float32)

            env_cfg.observations["base_action"] = ObservationGroupCfg(
                terms={"base_act": ObservationTermCfg(func=_zero_base_action, clip=(-100.0, 100.0))},
                concatenate_terms=True,
                enable_corruption=False,
            )

            # Hook ObservationManager.compute once so base_action (and optional handoff a_gen) use live actor obs360.
            if not getattr(ObservationManager, "_sf_res_patched", False):
                ObservationManager.compute = make_compute_with_base(
                    ObservationManager.compute,
                    pi_base_cpu,
                    pi_gen_cpu=pi_gen_cpu,
                    handoff_prob=handoff_prob,
                )
                ObservationManager._sf_res_patched = True

            # Optional General -> Sprint handoff action blending during coupled episodes.
            if pi_gen_cpu is not None and handoff_prob > 0.0:
                from mjlab.managers.action_manager import ActionManager

                if not getattr(ActionManager, "_sf_handoff_patched", False):
                    orig_proc = ActionManager.process_action

                    def proc_with_handoff(self, action: torch.Tensor) -> None:
                        uenv = self._env
                        blender = getattr(uenv, "_sf_handoff_blender", None)
                        if blender is None:
                            blender = HandoffBlender(
                                num_envs=uenv.num_envs,
                                device=uenv.device,
                                handoff_prob=handoff_prob,
                                handoff_vx=float(RES.handoff_vx),
                                fade_range=(fade_range[0], fade_range[1]),
                                max_handoff_steps=int(RES.handoff_max_steps),
                                downshift_prob=downshift_p,
                            )
                            uenv._sf_handoff_blender = blender
                        vx = uenv.scene["robot"].data.root_link_lin_vel_b[:, 0]
                        w_col = blender.step_weights(vx, uenv.episode_length_buf)
                        a_gen = getattr(uenv, "_sf_res_last_gen_act", None)
                        if a_gen is not None and (w_col < 1.0).any():
                            action = HandoffBlender.blend(a_gen, action.to(uenv.device), w_col)
                        return orig_proc(self, action)

                    ActionManager.process_action = proc_with_handoff
                    ActionManager._sf_handoff_patched = True

            SprintResidualActor = build_sprint_residual_actor_class()
            orig_construct = PPO.construct_algorithm

            def construct_residual_sf(obs, env, acfg, device):
                actor_cfg = copy.deepcopy(acfg["actor"])
                alg = orig_construct(obs, env, acfg, device)
                actor_cfg.pop("class_name", None)
                actor_cfg.pop("hidden_dims", None)
                pb_dev = copy.deepcopy(pi_base_cpu).to(device).eval()
                res_actor = SprintResidualActor(
                    obs=obs,
                    obs_groups=acfg["obs_groups"],
                    obs_set="actor",
                    output_dim=env.num_actions,
                    pi_base=pb_dev,
                    res_hidden_dims=res_hidden,
                    delta_max=delta_max_start,
                    est_detach_rl=not bool(TSF.SF.est_unfreeze_latent_rl),
                    freeze_est=freeze_est,
                    **actor_cfg,
                ).to(device)
                if load_est and (handoff_ckpt or pi_gen_cpu is not None):
                    n_est = load_estimator_weights(
                        res_actor.estimator,
                        ckpt_path=handoff_ckpt or None,
                        jit_module=pi_gen_cpu,
                        device=device,
                    )
                    src_name = os.path.basename(handoff_ckpt) if handoff_ckpt else os.path.basename(handoff_pt)
                    print(
                        f"[res] loaded {n_est} SharedEstimator tensors from {src_name} (freeze={freeze_est})",
                        flush=True,
                    )
                dist = getattr(res_actor, "distribution", None)
                if dist is not None and hasattr(dist, "std_param") and float(RES.res_std) > 0.0:
                    with torch.no_grad():
                        dist.std_param.data.fill_(float(RES.res_std))
                alg.actor = res_actor
                alg._raw_actor = res_actor
                ppo_params = [
                    p
                    for n, p in alg.actor.named_parameters()
                    if not n.startswith(("estimator.", "pi_base.")) and p.requires_grad
                ] + list(alg.critic.parameters())
                alg.optimizer = torch.optim.Adam(ppo_params, lr=alg.learning_rate)
                alg._up50_est_opt = (
                    None
                    if freeze_est
                    else torch.optim.AdamW(alg.actor.estimator.parameters(), lr=float(TSF.SF.est_lr), weight_decay=1e-4)
                )

                # Wrap alg.update once for online estimator training + residual symmetry loss + delta_max ramp.
                orig_upd = alg.update
                res_sym_w = float(RES.res_sym_w)
                max_iter_total = max(int(cfg.agent.max_iterations), 1)
                sym_params = [
                    p
                    for n, p in alg.actor.named_parameters()
                    if not n.startswith(("estimator.", "pi_base.")) and p.requires_grad
                ]
                sym_opt = torch.optim.Adam(sym_params, lr=float(alg.learning_rate) * 0.15) if res_sym_w > 0.0 else None
                p16 = torch.tensor(
                    [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11], device=device, dtype=torch.long
                )
                s16 = torch.tensor([-1.0, 1.0, 1.0, 1.0] * 4, device=device, dtype=torch.float32)
                cal_s = torch.tensor([1.0, -1.0, -1.0, -1.0], device=device, dtype=torch.float32)
                critic_warmup = int(os.environ.get("RLX_CRITIC_WARMUP", "0") or 0)
                st = {"it": 0}

                def upd_residual():
                    obs_buf = alg.storage.observations
                    est_metrics = {}
                    if (
                        (not freeze_est)
                        and alg._up50_est_opt is not None
                        and "est_hist" in obs_buf
                        and "est_targets" in obs_buf
                    ):
                        h_flat = obs_buf["est_hist"].reshape(-1, EST.HIST_LEN * EST.PROPRIO_DIM)
                        tgt = obs_buf["est_targets"].reshape(-1, EST.TARGET_DIM)
                        ema_buf = obs_buf["est_ema"].reshape(-1, EST.EMA_DIM) if "est_ema" in obs_buf else None
                        n_est = h_flat.shape[0]
                        bs = max(256, n_est // max(int(TSF.SF.est_mini_batches), 1))
                        acc = {}
                        est_steps = 0
                        alg.actor.estimator.train()
                        for _ in range(int(TSF.SF.est_epochs)):
                            perm = torch.randperm(n_est, device=h_flat.device)
                            for i0 in range(0, n_est, bs):
                                idx_e = perm[i0 : i0 + bs]
                                hist_bt = EST.unpack_est_hist(h_flat[idx_e], EST.HIST_LEN)
                                ema_b = ema_buf[idx_e] if ema_buf is not None else EST.fallback_ema_from_hist(hist_bt)
                                mu_raw, log_std, _ = alg.actor.estimator(hist_bt, ema_b)
                                loss_e, m_e = EST.compute_estimator_loss(mu_raw, log_std, tgt[idx_e])
                                alg._up50_est_opt.zero_grad(set_to_none=True)
                                loss_e.backward()
                                torch.nn.utils.clip_grad_norm_(alg.actor.estimator.parameters(), 1.0)
                                alg._up50_est_opt.step()
                                for k_e, v_e in m_e.items():
                                    acc[k_e] = acc.get(k_e, 0.0) + v_e
                                est_steps += 1
                        if est_steps > 0:
                            est_metrics = {f"est_{k_e}": v_e / est_steps for k_e, v_e in acc.items()}

                    sym_val = 0.0
                    d_sample = None
                    if (
                        sym_opt is not None
                        and st["it"] >= critic_warmup
                        and "actor" in obs_buf
                        and "base_action" in obs_buf
                    ):
                        obs_a = obs_buf["actor"]
                        n_tot = obs_a.shape[0] * obs_a.shape[1]
                        ns = min(2048, n_tot)
                        sidx = torch.randperm(n_tot, device=obs_a.device)[:ns]
                        x_o = obs_a.reshape(n_tot, obs_a.shape[-1])[sidx]
                        b_o = obs_buf["base_action"].reshape(n_tot, -1)[sidx]
                        h_o = EST.unpack_est_hist(obs_buf["est_hist"].reshape(n_tot, -1)[sidx], EST.HIST_LEN)
                        e_o = (
                            obs_buf["est_ema"].reshape(n_tot, EST.EMA_DIM)[sidx]
                            if "est_ema" in obs_buf
                            else EST.fallback_ema_from_hist(h_o)
                        )
                        c_o = (
                            obs_buf["est_cal"].reshape(n_tot, EST.CAL_DIM)[sidx]
                            if "est_cal" in obs_buf
                            else torch.zeros((ns, EST.CAL_DIM), device=obs_a.device)
                        )

                        x_m = TSF.TU._mirror_actor_360(x_o, p16, s16)
                        b_m = b_o[:, p16] * s16
                        h_m = TSF.TU._mirror_proprio_54(h_o, p16, s16)
                        e_m = TSF.TU._mirror_proprio_54(e_o.reshape(ns, 3, EST.PROPRIO_DIM), p16, s16).reshape(
                            ns, EST.EMA_DIM
                        )
                        c_m = c_o * cal_s
                        with torch.no_grad():
                            m1, l1, z1 = alg.actor.estimator(h_o, e_o)
                            m2, l2, z2 = alg.actor.estimator(h_m, e_m)
                            ctx1 = EST.format_ctx(m1, l1, z1, c_o)
                            ctx2 = EST.format_ctx(m2, l2, z2, c_m)
                        d1 = alg.actor.compute_residual(x_o, ctx1, b_o)
                        d2 = alg.actor.compute_residual(x_m, ctx2, b_m)[:, p16] * s16
                        sym_term = res_sym_w * torch.nn.functional.mse_loss(d1, d2)
                        sym_opt.zero_grad(set_to_none=True)
                        sym_term.backward()
                        torch.nn.utils.clip_grad_norm_(sym_params, 1.0)
                        sym_opt.step()
                        sym_val = float(sym_term.item())
                        d_sample = d1.detach()
                    elif "actor" in obs_buf and "base_action" in obs_buf:
                        with torch.no_grad():
                            obs_a = obs_buf["actor"]
                            n_tot = obs_a.shape[0] * obs_a.shape[1]
                            ns = min(2048, n_tot)
                            sidx = torch.randperm(n_tot, device=obs_a.device)[:ns]
                            x_o = obs_a.reshape(n_tot, obs_a.shape[-1])[sidx]
                            b_o = obs_buf["base_action"].reshape(n_tot, -1)[sidx]
                            if "est_hist" in obs_buf:
                                h_o = EST.unpack_est_hist(obs_buf["est_hist"].reshape(n_tot, -1)[sidx], EST.HIST_LEN)
                                e_o = (
                                    obs_buf["est_ema"].reshape(n_tot, EST.EMA_DIM)[sidx]
                                    if "est_ema" in obs_buf
                                    else EST.fallback_ema_from_hist(h_o)
                                )
                                c_o = (
                                    obs_buf["est_cal"].reshape(n_tot, EST.CAL_DIM)[sidx]
                                    if "est_cal" in obs_buf
                                    else torch.zeros((ns, EST.CAL_DIM), device=obs_a.device)
                                )
                                m1, l1, z1 = alg.actor.estimator(h_o, e_o)
                                ctx1 = EST.format_ctx(m1, l1, z1, c_o)
                            else:
                                ctx1 = torch.zeros((ns, EST.CTX_DIM), device=obs_a.device, dtype=obs_a.dtype)
                            d_sample = alg.actor.compute_residual(x_o, ctx1, b_o)

                    res_clip_frac = 0.0
                    res_abs_mean = 0.0
                    if d_sample is not None:
                        res_clip_frac, res_abs_mean = compute_residual_clip_metrics(
                            d_sample, float(alg.actor.delta_max.item())
                        )

                    out = run_with_frozen_params(orig_upd, sym_params, st["it"] < critic_warmup)
                    st["it"] += 1
                    if delta_max_end >= 0.0:
                        alg.actor.delta_max.fill_(
                            compute_ramped_delta_max(st["it"], max_iter_total, delta_max_start, delta_max_end)
                        )
                    if isinstance(out, dict):
                        out.update(est_metrics)
                        out["res_clip_frac"] = res_clip_frac
                        out["res_abs_mean"] = res_abs_mean
                        if delta_max_end >= 0.0:
                            out["res_delta_max"] = float(alg.actor.delta_max.item())
                        if res_sym_w > 0.0:
                            out["res_sym_loss"] = sym_val
                    return out

                alg.update = upd_residual
                return alg

            PPO.construct_algorithm = staticmethod(construct_residual_sf)
            TSF.RT10.add_nan_guard(env_cfg)
            dmax_desc = f"{delta_max_start:g}->{delta_max_end:g}" if delta_max_end >= 0.0 else f"{delta_max_start:g}"
            print(
                f"[res] SprintResidual ON: base={os.path.basename(base_pt)}, "
                f"res_hidden={res_hidden}, delta_max={dmax_desc}, res_std={float(RES.res_std):g}, "
                f"handoff={'ON' if pi_gen_cpu is not None and handoff_prob > 0 else 'OFF'} "
                f"(p={handoff_prob:.2f}, downshift_p={downshift_p:.2f}, load_est={load_est}, freeze_est={freeze_est})",
                flush=True,
            )
            return orig(task_id, cfg, log_dir)

        return orig_sf_patch(after_sf)

    TSF.patched_run_train = patched_residual_train
    TSF.main()


if __name__ == "__main__":
    main()
