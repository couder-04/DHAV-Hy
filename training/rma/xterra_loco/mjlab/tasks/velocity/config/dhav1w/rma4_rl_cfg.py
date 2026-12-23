"""RMA4 runner config (CPG prior, same actor/critic widths as RMA2/3)."""

from __future__ import annotations

from .rma2_rl_cfg import RMA2Runner, rma2_ppo_runner_cfg

RMA4Runner = RMA2Runner


def rma4_ppo_runner_cfg():
    cfg = rma2_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w/rma4"
    cfg.max_iterations = 16_000
    cfg.save_interval = 250
    cfg.num_steps_per_env = 24
    return cfg
