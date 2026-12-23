"""RMA3 high-speed PPO runner configuration."""

from __future__ import annotations

from .rma2_rl_cfg import RMA2Runner, rma2_ppo_runner_cfg

RMA3Runner = RMA2Runner


def rma3_ppo_runner_cfg():
    cfg = rma2_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w/rma3"
    cfg.max_iterations = 5_000
    cfg.save_interval = 100
    cfg.num_steps_per_env = 24
    return cfg
