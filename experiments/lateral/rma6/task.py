"""RMA6 task registration: phase-aware 76-d RMA4-2000 continuation."""
from __future__ import annotations
from mjlab.tasks.registry import register_mjlab_task
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma5_env_cfg import dhav1w_rma5_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma5_rl_cfg import RMA5Runner, rma5_ppo_runner_cfg


def rma6_env_cfg(play: bool = False):
    return dhav1w_rma5_env_cfg(play=play)


def rma6_rl_cfg():
    cfg = rma5_ppo_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w/rma6"
    cfg.max_iterations = 1000
    cfg.save_interval = 100
    return cfg


RMA6Runner = RMA5Runner
TASK_ID = "xTerra-Mjlab-Velocity-RMA6-Dhav1w"

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=rma6_env_cfg(),
    play_env_cfg=rma6_env_cfg(play=True),
    rl_cfg=rma6_rl_cfg(),
    runner_cls=RMA6Runner,
)
