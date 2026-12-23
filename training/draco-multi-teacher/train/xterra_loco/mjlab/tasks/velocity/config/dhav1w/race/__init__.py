"""DRACO race tasks for DHAV-Hy (training-only extension of the setters' dark repo).

Installed by ``scripts/install_race.py`` as
``xterra_loco/mjlab/tasks/velocity/config/dhav1w/race/`` and imported from
that package's ``__init__``. Registers:

  Race-Dhav1w-S1   warm-start stage: eval-like contact, yaw/omni lanes
  Race-Dhav1w-S2   speed stage: gate to 3.4 m/s, CaT on, 40 ms latency
  Race-Dhav1w-S3   polish stage: 60 ms latency, full disturbance set

All three keep the deploy contract (360 -> 16 plain MLP), so every checkpoint
is directly loadable by the setters' sim2sim/eval scripts.
"""

from mjlab.tasks.registry import register_mjlab_task

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import Dhav1wVelocityRunner

from .race_env_cfg import (dhav1w_race_c_env_cfg, dhav1w_race_env_cfg, dhav1w_race_r_env_cfg,
                           dhav1w_race_v2_env_cfg)
from .race_rl_cfg import race_ppo_runner_cfg
from .race_runner import RaceRunner

TASKS = {}
for _stage in ("s1", "s2", "s3"):
    _tid = f"Race-Dhav1w-{_stage.upper()}"
    register_mjlab_task(
        task_id=_tid,
        env_cfg=dhav1w_race_env_cfg(_stage),
        play_env_cfg=dhav1w_race_env_cfg(_stage, play=True),
        rl_cfg=race_ppo_runner_cfg(_stage),
        runner_cls=Dhav1wVelocityRunner,
    )
    TASKS[_stage] = _tid

# DRACO v2: multi-axis recoverability curriculum + privileged teacher -> student.
#   Race-Dhav1w-V2-Teacher  actor sees actor(360) + aux(12): training only
#   Race-Dhav1w-V2-Student  deployable 360 -> 16 plain MLP (the submission)
for _role in ("teacher", "student"):
    _tid = f"Race-Dhav1w-V2-{_role.capitalize()}"
    register_mjlab_task(
        task_id=_tid,
        env_cfg=dhav1w_race_v2_env_cfg(),
        play_env_cfg=dhav1w_race_v2_env_cfg(play=True),
        rl_cfg=race_ppo_runner_cfg("v2", role=_role),
        runner_cls=RaceRunner,
    )
    TASKS[f"v2_{_role}"] = _tid

# DRACO race R (notebooks/DRACO_race.ipynb), both warm-started from the pilot:
#   Race-Dhav1w-RA  Part A: safe up to 3.4 m/s on every terrain
#   Race-Dhav1w-RB  Part B: commands to 4.2 m/s, legs may skate past 3.44 m/s
for _part in ("a", "b"):
    _tid = f"Race-Dhav1w-R{_part.upper()}"
    register_mjlab_task(
        task_id=_tid,
        env_cfg=dhav1w_race_r_env_cfg(_part),
        play_env_cfg=dhav1w_race_r_env_cfg(_part, play=True),
        rl_cfg=race_ppo_runner_cfg(f"r{_part}"),
        runner_cls=RaceRunner,
    )
    TASKS[f"r{_part}"] = _tid

# Race-Dhav1w-RF: Part A focused on the pilot's measured failures (curbs + heavy high payload, steering)
register_mjlab_task(
    task_id="Race-Dhav1w-RF",
    env_cfg=dhav1w_race_r_env_cfg("a", focus=True),
    play_env_cfg=dhav1w_race_r_env_cfg("a", play=True, focus=True),
    rl_cfg=race_ppo_runner_cfg("rf"),
    runner_cls=RaceRunner,
)
TASKS["rf"] = "Race-Dhav1w-RF"

# Race-Dhav1w-RC: curb stepping (contact-triggered lift reflex), warm-started from race-long Part A
register_mjlab_task(
    task_id="Race-Dhav1w-RC",
    env_cfg=dhav1w_race_c_env_cfg(),
    play_env_cfg=dhav1w_race_c_env_cfg(play=True),
    rl_cfg=race_ppo_runner_cfg("rc"),
    runner_cls=RaceRunner,
)
TASKS["rc"] = "Race-Dhav1w-RC"

# Race-Dhav1w-Master: Jack of all trades, master of all (skating + curbs + ice + payload + roll-banking)
from .race_env_cfg import dhav1w_race_master_env_cfg

register_mjlab_task(
    task_id="Race-Dhav1w-Master",
    env_cfg=dhav1w_race_master_env_cfg(),
    play_env_cfg=dhav1w_race_master_env_cfg(play=True),
    rl_cfg=race_ppo_runner_cfg("master"),
    runner_cls=RaceRunner,
)
TASKS["master"] = "Race-Dhav1w-Master"
