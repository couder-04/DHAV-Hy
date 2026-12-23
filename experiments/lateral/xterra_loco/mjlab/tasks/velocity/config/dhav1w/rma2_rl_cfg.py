"""Phase-1 RL config and warm-start runner for full two-phase RMA."""

from __future__ import annotations

import os

import torch

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import (
    Dhav1wVelocityRunner,
)

_ACTOR_CLASS = "xterra_loco.mjlab.rl.rma2_model:RMAPrivilegedMLPModel"
_HIDDEN = (512, 256, 128)
_ONE_STEP = 60


def _baseline_current_indices(history_len: int) -> torch.Tensor:
    widths = (3, 3, 3, 16, 16, 16, 3)
    idx: list[int] = []
    off = 0
    for w in widths:
        start = off + (history_len - 1) * w
        idx.extend(range(start, start + w))
        off += history_len * w
    return torch.tensor(idx, dtype=torch.long)


class RMA2Runner(Dhav1wVelocityRunner):
    """Runner with warm start into the Phase-1 privileged actor."""

    def warm_start(self, path: str) -> None:
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] --warm_start: no such checkpoint: {path}")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        old_actor = ckpt["actor_state_dict"]
        old_critic = ckpt["critic_state_dict"]
        actor = self.alg.actor

        # Phase-1 checkpoint: same architecture, direct transfer.
        if "mu.0.weight" in old_actor and old_actor["mlp.0.weight"].shape == actor.state_dict()["mlp.0.weight"].shape:
            actor.load_state_dict(old_actor, strict=True)
            print("[INFO] RMA2 warm start: Phase-1 actor (mu + pi) transferred")
        else:
            new = {k: v.clone() for k, v in actor.state_dict().items()}
            w0 = new["mlp.0.weight"]
            if "history_encoder.0.weight" in old_actor:
                # Single-stage RMA: its mlp input is [current 60, history-z 16].
                # Keep the current-frame columns; reset the z columns because the
                # Phase-1 z now comes from mu(e_t).
                old_w = old_actor["mlp.0.weight"]
                if old_w.shape != w0.shape:
                    raise ValueError(f"unexpected single-stage RMA actor shape {tuple(old_w.shape)}")
                w0[:, :_ONE_STEP] = old_w[:, :_ONE_STEP]
                w0[:, _ONE_STEP:] = 0.0
                for k, v in old_actor.items():
                    if k == "mlp.0.weight":
                        continue
                    if k in new and new[k].shape == v.shape:
                        new[k] = v.to(new[k].device)
                print("[INFO] RMA2 warm start: current-frame policy from single-stage RMA; mu fresh")
            elif old_actor["mlp.0.weight"].shape[1] % _ONE_STEP == 0:
                # Baseline: map its newest-frame columns into the new first 60.
                old_w = old_actor["mlp.0.weight"]
                old_hist = old_w.shape[1] // _ONE_STEP
                idx = _baseline_current_indices(old_hist).to(old_w.device)
                w0[:, :_ONE_STEP] = old_w[:, idx].to(w0.device)
                w0[:, _ONE_STEP:] = 0.0
                for k, v in old_actor.items():
                    if k == "mlp.0.weight":
                        continue
                    if k in new and new[k].shape == v.shape:
                        new[k] = v.to(new[k].device)
                print("[INFO] RMA2 warm start: baseline current-frame policy; mu fresh")
            else:
                raise ValueError(
                    f"cannot warm-start RMA2 from actor shapes "
                    f"{ {k: tuple(v.shape) for k,v in old_actor.items() if 'mlp.0' in k} }"
                )
            actor.load_state_dict(new)

        critic = self.alg.critic
        new_critic = {k: v.clone() for k, v in critic.state_dict().items()}
        for k, v in old_critic.items():
            if k in new_critic and new_critic[k].shape == v.shape:
                new_critic[k] = v.to(new_critic[k].device)
        critic.load_state_dict(new_critic)

        self.current_learning_iteration = 0
        uenv = getattr(self.env, "unwrapped", self.env)
        if hasattr(uenv, "common_step_counter"):
            uenv.common_step_counter = 0
        print("[INFO] RMA2 warm start complete: counters reset")


def rma2_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    dist = {
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
        "std_range": (1e-6, 4.0),
    }
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=_HIDDEN,
            activation="elu",
            obs_normalization=False,
            distribution_cfg=dist,
            class_name=_ACTOR_CLASS,
        ),
        critic=RslRlModelCfg(
            hidden_dims=_HIDDEN,
            activation="elu",
            obs_normalization=False,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=5,
            num_mini_batches=8,
            learning_rate=7.0e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        obs_groups={
            "actor": ("actor", "env_params"),
            "critic": ("critic",),
        },
        experiment_name="mjlab/dhav1w/rma2",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=12_000,
        clip_actions=100.0,
    )
