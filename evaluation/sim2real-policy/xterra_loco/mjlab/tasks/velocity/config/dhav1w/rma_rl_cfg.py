"""RL config + runner for the DHAV-1W RMA task.

The actor is :class:`~xterra_loco.mjlab.rl.rma_model.RMAHistoryMLPModel`
(history encoder -> 16-d latent -> actor).  The critic stays the stock
privileged 414-d MLP.  The runner adds a layer-aware warm start from the
provided baseline checkpoint: the baseline's first actor layer is sliced down
to the CURRENT-frame columns, and the new latent columns start at zero, so the
RMA policy begins at the baseline's behaviour and learns to use ``z``.
"""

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

_ACTOR_CLASS = "xterra_loco.mjlab.rl.rma_model:RMAHistoryMLPModel"
_HIDDEN = (512, 256, 128)


class RMAVelocityRunner(Dhav1wVelocityRunner):
    """DHAV-1W runner with a layer-aware warm start for the RMA actor."""

    def warm_start(self, path: str) -> None:
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] --warm_start: no such checkpoint: {path}")

        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        old_actor = ckpt["actor_state_dict"]
        old_critic = ckpt["critic_state_dict"]

        actor = self.alg.actor

        # Donor is already an RMA checkpoint: same obs/action widths and same
        # model class, so a strict transfer is exactly what we want.
        if "history_encoder.0.weight" in old_actor:
            actor.load_state_dict(old_actor, strict=True)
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
            print(
                "[INFO] RMA warm start from an RMA checkpoint: actor (history "
                "encoder + latent policy), critic and action std transferred"
            )
            return

        new_actor = {k: v.clone() for k, v in actor.state_dict().items()}
        idx = actor.current_frame_idx.to(new_actor["mlp.0.weight"].device)
        for k, v in old_actor.items():
            if k == "mlp.0.weight":
                target = new_actor[k]
                # Keep only the baseline columns that attend to the newest frame.
                target[:, : actor.one_step] = v[:, idx.to(v.device)].to(target.device)
                target[:, actor.one_step :] = 0.0
            elif k in new_actor and new_actor[k].shape == v.shape:
                new_actor[k] = v.to(new_actor[k].device)
        actor.load_state_dict(new_actor)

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
        print(
            "[INFO] RMA warm start: history encoder fresh, actor current-frame "
            "columns from baseline, latent columns zero, critic + action std "
            "transferred"
        )


def rma_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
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
        experiment_name="mjlab/dhav1w/rma",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=2_500,
        clip_actions=100.0,
    )
