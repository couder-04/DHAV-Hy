"""DHAV-1W RMA task: history-adaptation actor + privileged critic.

Derived from the registered ``phase1-highspeed`` recipe so the observation,
action and reward contract are unchanged.  Differences:

* speed curriculum opened to 1.0 -> 2.5 m/s (baseline shipped at 0.5 -> 1.0);
* lateral / yaw commands kept at the checkpoint's trained +-0.5 envelope;
* domain randomisation widened to the xTerra operating envelope:
  payload COM +-7 cm in x/y and +14 cm in z, wheel friction 0.1..1.5,
  push velocity ~1.0 m/s (a 250 N x 0.1 s lateral impulse on 22.9 kg), actuator
  lag already supplied by the delayed-actuator training configuration;
* the 2 m drop column is removed from training (the task is uneven terrain and
  obstacles, not cliff landings) and its terrain share moved to flat.

The RMA model/runner live in ``xterra_loco.mjlab.rl``.
"""

from __future__ import annotations

import copy
import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.terrains import HfDiscreteObstaclesTerrainCfg

from xterra_loco.mjlab.terrains import BoxStairsArenaTerrainCfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import (
    dhav1w_phase1_highspeed_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr


def _tune_reward(cfg: ManagerBasedRlEnvCfg, name: str, **params) -> None:
    term = cfg.rewards.get(name)
    if term is not None:
        term.params = {**term.params, **params}


def dhav1w_rma_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)
    if play:
        return cfg

    # ---- speed envelope: the actual high-speed target ----
    # The inherited terrain-linked curriculum only reaches ~1.06 m/s while the
    # fleet is still climbing the terrain ladder, which is too slow a ramp for
    # this budget. Train a fixed 1.5 m/s envelope instead (stage 1); stage 2
    # raises it to 2.0 if the return is still improving.
    cfg.curriculum.pop("speed_levels", None)
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-0.5, 1.5)
    twist.ranges.lin_vel_y = (-0.5, 0.5)
    twist.ranges.ang_vel_z = (-0.5, 0.5)

    # Keep the exp-tracking kernel alive at the new ceiling: std = k*|cmd|.
    _tune_reward(cfg, "track_lin_vel_x", std_max=1.0)
    _tune_reward(cfg, "track_avg_lin_vel_xy", std_max=0.7)
    _tune_reward(cfg, "directional_progress", max_progress_rate=2.5)

    # ---- energy: low-priority CoT term (speed stays the primary objective) ----
    cfg.rewards["cost_of_transport"] = RewardTermCfg(
        func=xr.cost_of_transport,
        weight=-0.01,
        params={
            "command_name": "twist",
            "command_threshold": 0.1,
            "v_floor": 0.3,
        },
    )
    # Stepping over stairs/obstacles briefly lifts wheels and pitches the
    # trunk. Do not tax those motions: air/contact-cycle terms go to zero, and
    # the world-z stability terms are loosened so climbing is not outbid by
    # the flat-ground posture penalty.
    for _name, _w in (
        ("wheel_air_dwell", 0.0),
        ("wheel_contact_cycles", 0.0),
        ("lin_vel_z", -0.5),
        ("base_height", -1.0),
        ("flat_orientation", -1.5),
    ):
        _term = cfg.rewards.get(_name)
        if _term is not None:
            _term.weight = _w

    # ---- domain randomisation from the xTerra operating envelope ----
    # Payload COM: PDF says +-7 cm in x/y and +14 cm in z.  Mass band is the
    # inherited -1/+10.8 kg trunk band (>= the 10 kg requirement).
    inertia = cfg.events["base_inertia"]
    inertia.params = {
        **inertia.params,
        "t1_range": (-0.07, 0.07),
        "t2_range": (-0.07, 0.07),
        "t3_range": (-0.03, 0.14),
    }
    # Surface friction unknown; broad band but not numerically impossible.
    friction = cfg.events.get("foot_friction")
    if friction is not None:
        friction.params["ranges"] = (0.1, 1.5)
        friction.params["operation"] = "abs"
    # 250 N for 0.1 s on a ~23 kg robot is ~1.1 m/s root velocity change.
    push = cfg.events.get("push_robot")
    if push is not None:
        push.interval_range_s = (3.0, 6.0)
        push.params["velocity_range"] = {
            "x": (-1.0, 1.0),
            "y": (-1.0, 1.0),
            "z": (-0.4, 0.4),
            "roll": (-0.52, 0.52),
            "pitch": (-0.52, 0.52),
            "yaw": (-1.0, 1.0),
        }

    # ---- safety: one non-finite physics state must not poison the batch ----
    cfg.terminations["nan_detection"] = TerminationTermCfg(
        func=envs_mdp.nan_detection
    )
    # Sanitise terrain-raycast misses on box-stair geometry.
    _hs = cfg.observations["critic"].terms.get("height_scan")
    if _hs is not None:
        _hs.func = xo.safe_height_scan

    # ---- terrain: uneven/slopes, no 2 m cliff landings ----
    terrain = cfg.scene.terrain
    assert terrain is not None and terrain.terrain_generator is not None
    gen = copy.deepcopy(terrain.terrain_generator)
    gen.sub_terrains.pop("drop2m", None)
    # Stairs and discrete obstacles: the 8-10 cm band the PDF asks for.
    gen.sub_terrains["stairs"] = BoxStairsArenaTerrainCfg(
        proportion=0.10,
        step_width=0.6,
        step_height_range=(0.06, 0.10),
        platform_width=2.0,
    )
    gen.sub_terrains["discrete_obstacles"] = HfDiscreteObstaclesTerrainCfg(
        proportion=0.10,
        obstacle_width_range=(0.06, 0.16),
        obstacle_height_range=(0.06, 0.10),
        num_obstacles=16,
        horizontal_scale=0.2,
        platform_width=1.0,
    )
    if "flat" in gen.sub_terrains:
        gen.sub_terrains["flat"].proportion = 0.25
    if "random_rough" in gen.sub_terrains:
        gen.sub_terrains["random_rough"].proportion = 0.25
    terrain.terrain_generator = gen
    # Warm-starting: skip the trivial first two rows.
    terrain.max_init_terrain_level = 2

    return cfg
