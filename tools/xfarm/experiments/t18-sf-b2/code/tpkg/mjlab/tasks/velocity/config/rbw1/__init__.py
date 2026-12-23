"""Register the Tloco RBV-1W (wheeled) high-speed velocity task.

Registers ``Tloco-Mjlab-Velocity-HighSpeed-Rbw1-Phase1``: phase1's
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

from .gait_env_cfg import rbw1_gait_env_cfg
from .launch_env_cfg import rbw1_launch_env_cfg
from .phase1_highspeed_env_cfg import rbw1_phase1_highspeed_env_cfg
from .rl_cfg import (
    Rbw1VelocityRunner,
    rbw1_phase1_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="Tloco-Mjlab-Velocity-HighSpeed-Rbw1-Phase1",
    env_cfg=rbw1_phase1_highspeed_env_cfg(),
    play_env_cfg=rbw1_phase1_highspeed_env_cfg(play=True),
    rl_cfg=rbw1_phase1_ppo_runner_cfg(),
    runner_cls=Rbw1VelocityRunner,
)

register_mjlab_task(
    task_id="Tloco-Mjlab-Velocity-Gait-Rbw1",
    env_cfg=rbw1_gait_env_cfg(),
    play_env_cfg=rbw1_gait_env_cfg(play=True),
    rl_cfg=rbw1_phase1_ppo_runner_cfg(),
    runner_cls=Rbw1VelocityRunner,
)

register_mjlab_task(
    task_id="Tloco-Mjlab-Velocity-Launch-Rbw1",
    env_cfg=rbw1_launch_env_cfg(),
    play_env_cfg=rbw1_launch_env_cfg(play=True),
    rl_cfg=rbw1_phase1_ppo_runner_cfg(),
    runner_cls=Rbw1VelocityRunner,
)
