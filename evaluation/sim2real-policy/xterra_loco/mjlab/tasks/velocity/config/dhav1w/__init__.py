"""Register the xTerra DHAV-1W (wheeled) high-speed velocity task.

Registers ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``: phase1's
obs/action/reward contract on the high-speed terrain (25 deg slope columns,
uneven ramping to 0.10 m, a 0.20-share 2 m drop). The speed curriculum ramps x
from 0.5 to 1.0 m/s -- a starting baseline, not a ceiling. Pure ROLLING tops out
at WHEEL_MAX_SPEED 40 rad/s x 0.086 m = 3.44 m/s, but that bounds the wheels
rather than the robot, which can also propel itself with its legs; see the
headroom note in ``phase1_highspeed_env_cfg.py``.

Training is stock PPO on a plain MLP actor-critic (``rl/runner.py``); the runner
subclass only asserts the interleaved deploy contract at startup (see
``rl_cfg.py``).
"""

from mjlab.tasks.registry import register_mjlab_task

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .rl_cfg import (
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
)
from .rma_env_cfg import dhav1w_rma_env_cfg
from .rma_rl_cfg import RMAVelocityRunner, rma_ppo_runner_cfg
from .rma2_env_cfg import dhav1w_rma2_env_cfg
from .rma2_rl_cfg import RMA2Runner, rma2_ppo_runner_cfg
from .rma3_env_cfg import dhav1w_rma3_env_cfg
from .rma3_rl_cfg import RMA3Runner, rma3_ppo_runner_cfg
from .rma4_env_cfg import dhav1w_rma4_env_cfg
from .rma4_rl_cfg import RMA4Runner, rma4_ppo_runner_cfg
from .rma5_env_cfg import dhav1w_rma5_env_cfg
from .rma5_rl_cfg import RMA5Runner, rma5_ppo_runner_cfg

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-RMA-Dhav1w",
    env_cfg=dhav1w_rma_env_cfg(),
    play_env_cfg=dhav1w_rma_env_cfg(play=True),
    rl_cfg=rma_ppo_runner_cfg(),
    runner_cls=RMAVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-RMA2-Dhav1w",
    env_cfg=dhav1w_rma2_env_cfg(),
    play_env_cfg=dhav1w_rma2_env_cfg(play=True),
    rl_cfg=rma2_ppo_runner_cfg(),
    runner_cls=RMA2Runner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-RMA3-Reward-Dhav1w",
    env_cfg=dhav1w_rma3_env_cfg(mode="reward"),
    play_env_cfg=dhav1w_rma3_env_cfg(mode="reward", play=True),
    rl_cfg=rma3_ppo_runner_cfg(),
    runner_cls=RMA3Runner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-RMA3-Brake-Dhav1w",
    env_cfg=dhav1w_rma3_env_cfg(mode="brake"),
    play_env_cfg=dhav1w_rma3_env_cfg(mode="brake", play=True),
    rl_cfg=rma3_ppo_runner_cfg(),
    runner_cls=RMA3Runner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-RMA4-Dhav1w",
    env_cfg=dhav1w_rma4_env_cfg(),
    play_env_cfg=dhav1w_rma4_env_cfg(play=True),
    rl_cfg=rma4_ppo_runner_cfg(),
    runner_cls=RMA4Runner,
)


register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-RMA5-Dhav1w",
    env_cfg=dhav1w_rma5_env_cfg(),
    play_env_cfg=dhav1w_rma5_env_cfg(play=True),
    rl_cfg=rma5_ppo_runner_cfg(),
    runner_cls=RMA5Runner,
)
