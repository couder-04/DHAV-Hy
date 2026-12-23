"""RMA5 Stage-1 PPO config (1500 iterations)."""

from __future__ import annotations

from .rma4_rl_cfg import RMA4Runner, rma4_ppo_runner_cfg

RMA5Runner = RMA4Runner


def rma5_ppo_runner_cfg():
    cfg = rma4_ppo_runner_cfg()
    cfg.actor.class_name = "xterra_loco.mjlab.rl.rma5_model:RMA5PrivilegedMLPModel"
    cfg.experiment_name = "mjlab/dhav1w/rma5"
    cfg.max_iterations = 1_500
    cfg.save_interval = 100
    cfg.num_steps_per_env = 24
    return cfg
