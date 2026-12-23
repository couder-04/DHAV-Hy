#!/usr/bin/env python3
"""Evaluate an RMA/DHAV-1W checkpoint with the stock command-sweep harness.

The RMA actor is a history encoder -> 16-d latent -> MLP over
``[current 60-d frame, z]``.  The stock eval only knows how to rebuild a plain
MLP, so this wrapper patches its checkpoint loader and then reuses the full
``eval_policy_dhav1w`` battery (flat/uneven/stairs, CSV + figures).

    python scripts/eval_rma_dhav1w.py --policy <model.pt> --terrain flat \
        --axes forward lateral yaw --vx -1 -0.5 0 0.5 1 1.5 2 2.5 \
        --vy -0.5 0.5 --wz -0.5 0.5 --duration 8 --transient 2.5 \
        --out analysis/rma_eval
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))

import eval_policy_dhav1w as E  # noqa: E402
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
from xterra_loco.mjlab.rl.rma_model import RMAHistoryMLPModel  # noqa: E402


class _RMAInference(nn.Module):
    """Expose the RSL-RL model through the eval driver's ``act_inference`` API."""

    def __init__(self, model: RMAHistoryMLPModel) -> None:
        super().__init__()
        self.model = model

    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        return self.model({"actor": obs}, stochastic_output=False)


def _load_rma_policy(policy_path: str, legacy: bool = False, deploy_cfg=None):
    ckpt = torch.load(policy_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "actor_state_dict" not in ckpt:
        raise ValueError(f"{policy_path} is not an rsl_rl checkpoint")
    sd = ckpt["actor_state_dict"]
    if "history_encoder.0.weight" not in sd:
        raise ValueError(
            f"{policy_path} is not an RMA checkpoint (no history_encoder.* keys)"
        )
    h0 = sd["mlp.0.weight"].shape[0]
    h1 = sd["mlp.2.weight"].shape[0]
    h2 = sd["mlp.4.weight"].shape[0]
    latent = sd["mlp.0.weight"].shape[1] - E.drv.NUM_ONE_STEP_OBS_POSE
    obs = {
        "actor": torch.zeros(1, E.drv.NUM_ONE_STEP_OBS_POSE * 6),
        "critic": torch.zeros(1, 414),
    }
    model = RMAHistoryMLPModel(
        obs,
        {"actor": ["actor"], "critic": ["critic"]},
        "actor",
        16,
        hidden_dims=(h0, h1, h2),
        activation="elu",
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
            "std_range": (1e-6, 4.0),
        },
        latent_dim=latent,
    )
    model.load_state_dict(sd)
    model.eval()
    print(
        f"[INFO] Loaded RMA actor: 360 -> {latent} latent -> "
        f"{h0}->{h1}->{h2}->16, iter {ckpt.get('iter', '?')}"
    )
    return "mlp", _RMAInference(model), E.drv.NUM_ONE_STEP_OBS_POSE, 6


if __name__ == "__main__":
    drv._build_torch_policy = _load_rma_policy
    E.main()
