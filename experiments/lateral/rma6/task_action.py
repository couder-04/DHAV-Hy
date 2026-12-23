from mjlab.tasks.registry import register_mjlab_task
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma6_action_env_cfg import dhav1w_rma6_action_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma6_action_rl_cfg import RMA6ActionRunner, rma6_action_ppo_runner_cfg
TASK_ID = "xTerra-Mjlab-Velocity-RMA6-Action-Dhav1w"
register_mjlab_task(task_id=TASK_ID, env_cfg=dhav1w_rma6_action_env_cfg(), play_env_cfg=dhav1w_rma6_action_env_cfg(play=True), rl_cfg=rma6_action_ppo_runner_cfg(), runner_cls=RMA6ActionRunner)
