"""Full two-phase RMA task for DHAV-1W.

Phase 1 uses a privileged environment vector ``e_t`` (payload, COM, base
inertia, wheel friction, motor gain) and an encoder ``mu(e_t)->z``.  The actor
history is 25 frames at 50 Hz (~0.5 s), matching the RMA paper's temporal
window; the base policy consumes only the current 60-d frame plus ``z``.
Phase 2 trains the adaptation module on this same history.
"""

from __future__ import annotations

import copy
import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.terrains import HfDiscreteObstaclesTerrainCfg

from xterra_loco.mjlab.terrains import BoxStairsArenaTerrainCfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import (
    dhav1w_phase1_highspeed_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp import terminations as xt
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import speed_from_step

_HISTORY = 25
_ONE_STEP = 60


def _set_weight(cfg: ManagerBasedRlEnvCfg, name: str, weight: float) -> None:
    term = cfg.rewards.get(name)
    if term is not None:
        term.weight = weight


def _tune(cfg: ManagerBasedRlEnvCfg, name: str, **params) -> None:
    term = cfg.rewards.get(name)
    if term is not None:
        term.params = {**term.params, **params}


def _add_env_params_obs(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.observations["env_params"] = ObservationGroupCfg(
        terms={
            "env_params": ObservationTermCfg(func=xo.rma_env_params),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )
    cfg.observations["actor"].history_length = _HISTORY


_SAFE_FUNCS = {
    "builtin_sensor": xo.safe_builtin_sensor,
    "joint_vel_rel": xo.safe_joint_vel_rel,
    "projected_gravity": xo.safe_projected_gravity,
    "last_action": xo.safe_last_action,
    "generated_commands": xo.safe_generated_commands,
    "height_scan": xo.safe_height_scan,
    "foot_air_time": xo.safe_foot_air_time,
    "foot_contact": xo.safe_foot_contact,
    "foot_contact_forces": xo.safe_foot_contact_forces,
    "joint_pos_rel_without_wheel": xo.safe_joint_pos_rel_without_wheel,
}


def _apply_safe_observations(cfg: ManagerBasedRlEnvCfg) -> None:
    for group in ("actor", "critic", "env_params"):
        g = cfg.observations.get(group)
        if g is None:
            continue
        for term in g.terms.values():
            name = getattr(term.func, "__name__", "")
            if name in _SAFE_FUNCS:
                term.func = _SAFE_FUNCS[name]


def dhav1w_rma2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)
    _add_env_params_obs(cfg)
    _apply_safe_observations(cfg)
    if play:
        return cfg

    # ---- speed / command envelope ----
    cfg.curriculum.pop("speed_levels", None)
    from mjlab.managers import CurriculumTermCfg

    cfg.curriculum["speed_levels"] = CurriculumTermCfg(
        func=speed_from_step,
        params={
            "command_name": "twist",
            "x_min": 1.0,
            "x_max": 3.0,
            "ramp_steps": 120_000,
        },
    )
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-1.0, 1.0)
    twist.ranges.lin_vel_y = (-1.0, 1.0)
    twist.ranges.ang_vel_z = (-1.5, 1.5)
    twist.resampling_time_range = (7.0, 7.0)
    twist.rel_standing_envs = 0.10
    twist.rel_atcap_envs = 0.10
    twist.atcap_band_frac = 0.10
    twist.rel_lowspeed_envs = 0.0

    # ---- reward emphasis: speed primary, lateral/yaw real, CoT low ----
    _tune(cfg, "track_lin_vel_x", std_max=1.2)
    _tune(cfg, "track_lin_vel_y", std_max=0.6)
    _tune(cfg, "track_ang_vel_z", std_max=0.6)
    _tune(cfg, "track_avg_lin_vel_xy", std_max=0.8)
    _tune(cfg, "directional_progress", max_progress_rate=3.0)
    _set_weight(cfg, "track_lin_vel_x", 1.5)
    _set_weight(cfg, "track_lin_vel_y", 1.5)
    _set_weight(cfg, "track_ang_vel_z", 2.0)
    _set_weight(cfg, "directional_progress", 0.2)
    _set_weight(cfg, "lin_vel_z", -1.0)
    _set_weight(cfg, "base_height", -3.0)
    _set_weight(cfg, "flat_orientation", -2.0)
    _set_weight(cfg, "joint_deviation_hip", -0.5)
    _set_weight(cfg, "wheel_air_dwell", 0.0)
    _set_weight(cfg, "wheel_contact_cycles", 0.0)
    cfg.rewards["cost_of_transport"] = RewardTermCfg(
        func=xr.cost_of_transport,
        weight=-0.005,
        params={"command_name": "twist", "command_threshold": 0.1, "v_floor": 0.3},
    )
    cfg.rewards["overspeed"] = RewardTermCfg(
        func=xr.overspeed_l2,
        weight=-2.0,
        params={"command_name": "twist", "margin": 0.30,
                "command_threshold": 0.1},
    )
    cfg.rewards["wheel_track_width"] = RewardTermCfg(
        func=xr.wheel_track_width,
        weight=-20.0,
        params={"min_sep": 0.20},
    )

    # ---- domain randomisation ----
    inertia = cfg.events["base_inertia"]
    inertia.params = {
        **inertia.params,
        "t1_range": (-0.07, 0.07),
        "t2_range": (-0.07, 0.07),
        "t3_range": (-0.03, 0.14),
    }
    friction = cfg.events.get("foot_friction")
    if friction is not None:
        friction.params["ranges"] = (0.1, 1.5)
        friction.params["operation"] = "abs"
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
    cfg.events["motor_gain"] = EventTermCfg(
        func=xdr.motor_gain,
        mode="startup",
        params={"gain_range": (0.9, 1.1)},
    )

    # ---- terrain: uneven, slopes, stairs, discrete obstacles ----
    terrain = cfg.scene.terrain
    assert terrain is not None and terrain.terrain_generator is not None
    gen = copy.deepcopy(terrain.terrain_generator)
    gen.sub_terrains.pop("drop2m", None)
    gen.sub_terrains["stairs"] = BoxStairsArenaTerrainCfg(
        proportion=0.12,
        step_width=0.6,
        step_height_range=(0.06, 0.10),
        platform_width=2.0,
    )
    gen.sub_terrains["discrete_obstacles"] = HfDiscreteObstaclesTerrainCfg(
        proportion=0.12,
        obstacle_width_range=(0.06, 0.16),
        obstacle_height_range=(0.06, 0.10),
        num_obstacles=16,
        horizontal_scale=0.2,
        platform_width=1.0,
    )
    if "flat" in gen.sub_terrains:
        gen.sub_terrains["flat"].proportion = 0.21
    if "random_rough" in gen.sub_terrains:
        gen.sub_terrains["random_rough"].proportion = 0.21
    # slopes keep 0.15/0.15 => 0.21+0.21+0.15+0.15+0.12+0.12 = 0.96
    # bump flat to make the proportions sum to 1.0
    if "flat" in gen.sub_terrains:
        gen.sub_terrains["flat"].proportion = 0.25
    terrain.terrain_generator = gen
    terrain.max_init_terrain_level = 2

    # ---- numerical safety ----
    cfg.terminations["nan_detection"] = TerminationTermCfg(func=envs_mdp.nan_detection)
    cfg.terminations["leg_crossing"] = TerminationTermCfg(
        func=xt.leg_crossing, params={"min_sep": 0.08}
    )
    _hs = cfg.observations["critic"].terms.get("height_scan")
    if _hs is not None:
        _hs.func = xo.safe_height_scan

    return cfg
