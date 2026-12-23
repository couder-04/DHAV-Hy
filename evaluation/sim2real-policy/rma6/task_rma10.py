from mjlab.tasks.registry import register_mjlab_task
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma10_env_cfg import dhav1w_rma10_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma4_rl_cfg import rma4_ppo_runner_cfg, RMA4Runner
TASK_ID = "xTerra-Mjlab-Velocity-RMA10-Dhav1w"
register_mjlab_task(task_id=TASK_ID, env_cfg=dhav1w_rma10_env_cfg(), play_env_cfg=dhav1w_rma10_env_cfg(play=True), rl_cfg=rma4_ppo_runner_cfg(), runner_cls=RMA4Runner)
