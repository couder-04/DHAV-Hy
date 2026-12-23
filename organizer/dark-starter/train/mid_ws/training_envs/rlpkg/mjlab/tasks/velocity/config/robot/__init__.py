"""Register the rlp robot (wheeled) high-speed velocity task.

Registers ``rlp-Mjlab-Velocity-HighSpeed-robot-Phase1``: phase1's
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

from .gait_env_cfg import robot_gait_env_cfg
from .launch_env_cfg import robot_launch_env_cfg
from .phase1_highspeed_env_cfg import robot_phase1_highspeed_env_cfg
from .rl_cfg import (
    robotVelocityRunner,
    robot_phase1_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="rlp-Mjlab-Velocity-HighSpeed-robot-Phase1",
    env_cfg=robot_phase1_highspeed_env_cfg(),
    play_env_cfg=robot_phase1_highspeed_env_cfg(play=True),
    rl_cfg=robot_phase1_ppo_runner_cfg(),
    runner_cls=robotVelocityRunner,
)

register_mjlab_task(
    task_id="rlp-Mjlab-Velocity-Gait-robot",
    env_cfg=robot_gait_env_cfg(),
    play_env_cfg=robot_gait_env_cfg(play=True),
    rl_cfg=robot_phase1_ppo_runner_cfg(),
    runner_cls=robotVelocityRunner,
)

register_mjlab_task(
    task_id="rlp-Mjlab-Velocity-Launch-robot",
    env_cfg=robot_launch_env_cfg(),
    play_env_cfg=robot_launch_env_cfg(play=True),
    rl_cfg=robot_phase1_ppo_runner_cfg(),
    runner_cls=robotVelocityRunner,
)
