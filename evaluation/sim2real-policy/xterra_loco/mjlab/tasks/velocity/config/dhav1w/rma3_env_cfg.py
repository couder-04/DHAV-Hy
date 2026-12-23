"""RMA3 high-speed wheel-leg task.

Two variants share one env recipe:

* ``mode="reward"``: wheels are clipped to the realistic asphalt rolling
  envelope (36 rad/s) and the policy must discover the gallop from rewards.
* ``mode="brake"``: the wheel velocity target is explicitly blended to a braked
  foot above 3.1 m/s, forcing the legs to supply propulsion.

Both variants start from the validated RMA2 Phase-1 checkpoint and use the
same diagonal-trot, leg-sweep, limit, and CoM guards.
"""

from __future__ import annotations

import copy
import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfgs import AXLE_SITES
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma2_env_cfg import (
    dhav1w_rma2_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp import rma3_metrics as r3m
from xterra_loco.mjlab.tasks.velocity.mdp import rma3_rewards as r3
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import speed_from_step
from xterra_loco.mjlab.tasks.velocity.mdp.rma3_actions import (
    RMA3WheelVelocityActionCfg,
)

WHEEL_ROLL_ASPHALT = 36.0
WHEEL_ROLL_GRASS = 29.5
WHEEL_ROLL_DEEP_SAG = 34.2
WHEEL_NO_LOAD_SAGGED = 40.5
WHEEL_RADIUS = 0.086

V_GATE_START = 3.0
V_GATE_END = 3.6


def _set(cfg: ManagerBasedRlEnvCfg, name: str, weight: float) -> None:
    term = cfg.rewards.get(name)
    if term is not None:
        term.weight = weight


def _tune(cfg: ManagerBasedRlEnvCfg, name: str, **params) -> None:
    term = cfg.rewards.get(name)
    if term is not None:
        term.params = {**term.params, **params}


def _wheel_action_cfg(old, mode: str):
    clip = {".*_wheel_joint": (-WHEEL_ROLL_ASPHALT, WHEEL_ROLL_ASPHALT)}
    if mode == "brake":
        return RMA3WheelVelocityActionCfg(
            entity_name=old.entity_name,
            actuator_names=old.actuator_names,
            scale=old.scale,
            offset=old.offset,
            preserve_order=old.preserve_order,
            clip=clip,
            use_default_offset=old.use_default_offset,
            command_name="twist",
            brake_start=3.10,
            brake_width=0.30,
            brake_target=WHEEL_ROLL_ASPHALT,
        )
    old = copy.copy(old)
    old.clip = clip
    return old


def dhav1w_rma3_env_cfg(mode: str = "reward", play: bool = False) -> ManagerBasedRlEnvCfg:
    if mode not in ("reward", "brake"):
        raise ValueError(f"RMA3 mode must be 'reward' or 'brake', got {mode!r}")
    cfg = dhav1w_rma2_env_cfg(play=play)

    # ---- realistic wheel envelope ----
    for leg in ("FL", "FR", "RL", "RR"):
        name = f"Vel_{leg}"
        if name in cfg.actions:
            cfg.actions[name] = _wheel_action_cfg(cfg.actions[name], mode)

    # ---- speed / command schedule ----
    cfg.curriculum.pop("speed_levels", None)
    cfg.curriculum["speed_levels"] = CurriculumTermCfg(
        func=speed_from_step,
        params={
            "command_name": "twist",
            "x_min": 3.0,
            "x_max": 4.5,
            "ramp_steps": 24_000,
        },
    )
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-1.0, 3.0)
    twist.ranges.lin_vel_y = (-1.0, 1.0)
    twist.ranges.ang_vel_z = (-1.5, 1.5)
    twist.resampling_time_range = (7.0, 7.0)
    twist.rel_standing_envs = 0.05
    twist.rel_atcap_envs = 0.35
    twist.atcap_band_frac = 0.10
    twist.rel_probe_envs = 0.10
    twist.rel_lowspeed_envs = 0.05

    # ---- tracking kernels must stay alive above 3 m/s ----
    _tune(cfg, "track_lin_vel_x", std_max=1.8)
    _tune(cfg, "track_avg_lin_vel_xy", std_max=1.2)
    _tune(cfg, "directional_progress", max_progress_rate=4.5)
    _tune(cfg, "overspeed", margin=0.50, command_threshold=0.1)
    _set(cfg, "track_lin_vel_x", 2.0)
    _set(cfg, "directional_progress", 0.3)

    # ---- low-speed reaction-diffusion; high-speed gallop lane ----
    _set(cfg, "wheel_air_dwell", 0.0)
    _set(cfg, "joint_pos_penalty", 0.0)
    _set(cfg, "stand_still", -2.0)
    _set(cfg, "action_rate", -0.04)
    _set(cfg, "smoothness", -0.02)
    _set(cfg, "wheel_action_rate", -0.005)
    _set(cfg, "wheel_action_smoothness", -0.0025)
    _set(cfg, "no_command_motion", -0.02)
    _set(cfg, "soft_landing", -0.002)

    if "motor_gain" in cfg.events:
        cfg.events["motor_gain"] = dataclasses.replace(
            cfg.events["motor_gain"],
            params={
                "gain_range": (0.90, 1.10),
                "voltage_range": (0.85, 1.05),
                "torque_const_range": (0.90, 1.10),
                "wheel_loop_range": (0.70, 1.30),
            },
        )

    cfg.rewards["wheel_air_dwell_speed"] = RewardTermCfg(
        func=r3.wheel_air_dwell_speed,
        weight=-1.0,
        params={
            "sensor_name": "wheels_ground_contact",
            "command_name": "twist",
            "grace": 0.01,
            "ramp": 0.04,
            "speed_relax": 0.90,
            "v_start": V_GATE_START,
            "v_end": V_GATE_END,
        },
    )
    cfg.rewards["joint_pos_penalty_speed"] = RewardTermCfg(
        func=r3.joint_pos_penalty_speed,
        weight=-0.5,
        params={
            "command_name": "twist",
            "asset_cfg": SceneEntityCfg("robot", joint_names=(
                ".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")),
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.1,
            "command_threshold": 0.1,
            "speed_relax": 0.70,
            "v_start": V_GATE_START,
            "v_end": V_GATE_END,
        },
    )
    cfg.rewards["leg_sweep"] = RewardTermCfg(
        func=r3.leg_sweep_reward,
        weight=0.5,
        params={
            "command_name": "twist",
            "v_start": V_GATE_START,
            "v_end": V_GATE_END,
            "a_ref": 3.0,
            "ema": 0.25,
        },
    )
    cfg.rewards["diagonal_trot"] = RewardTermCfg(
        func=r3.diagonal_trot_reward,
        weight=0.3,
        params={
            "sensor_name": "wheels_ground_contact",
            "command_name": "twist",
            "std": 0.10,
            "max_err": 0.35,
            "v_start": V_GATE_START,
            "v_end": V_GATE_END,
        },
    )
    cfg.rewards["diagonal_flight"] = RewardTermCfg(
        func=r3.diagonal_flight_reward,
        weight=0.15,
        params={
            "sensor_name": "wheels_ground_contact",
            "command_name": "twist",
            "grace": 0.02,
            "v_start": V_GATE_START,
            "v_end": V_GATE_END,
        },
    )
    cfg.rewards["wheel_speed_reserve"] = RewardTermCfg(
        func=r3.wheel_speed_reserve,
        weight=-0.08,
        params={
            "sensor_name": "wheels_ground_contact",
            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_wheel_joint",)),
            "soft": 34.5,
            "hard": WHEEL_ROLL_ASPHALT,
            "contact_threshold": 1.0,
        },
    )
    cfg.rewards["joint_limit_margin"] = RewardTermCfg(
        func=r3.joint_limit_margin,
        weight=-50.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_calf_joint",)),
            "margin": 0.05,
        },
    )
    cfg.rewards["torque_reserve"] = RewardTermCfg(
        func=xr.torque_reserve,
        weight=-0.05,
        params={"u0": 0.90, "asset_cfg": SceneEntityCfg("robot")},
    )
    cfg.rewards["joint_velocity_reserve"] = RewardTermCfg(
        func=xr.joint_velocity_reserve,
        weight=-0.02,
        params={
            "u0": 0.85,
            "asset_cfg": SceneEntityCfg("robot"),
            "max_excess": 1.0,
        },
    )
    cfg.rewards["com_margin_low_speed"] = RewardTermCfg(
        func=r3.com_margin_low_speed,
        weight=-2.0,
        params={
            "sensor_name": "wheels_ground_contact",
            "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
            "command_name": "twist",
            "alpha": 0.10,
            "safety_margin": 0.03,
            "min_contacts": 3,
            "v_start": V_GATE_START,
            "v_end": V_GATE_END,
        },
    )
    cfg.metrics["wheel_command_saturation"] = MetricsTermCfg(
        func=r3m.wheel_command_saturation,
        params={"limit": WHEEL_ROLL_ASPHALT, "threshold": 0.98},
    )
    cfg.metrics["done_rate"] = MetricsTermCfg(func=r3m.done_rate, params={})

    # ---- terrain: high-speed flat / rough / slopes, no stairs at 4+ m/s ----
    terrain = cfg.scene.terrain
    assert terrain is not None and terrain.terrain_generator is not None
    gen = copy.deepcopy(terrain.terrain_generator)
    gen.sub_terrains.pop("stairs", None)
    gen.sub_terrains.pop("discrete_obstacles", None)
    if "flat" in gen.sub_terrains:
        gen.sub_terrains["flat"].proportion = 0.30
    if "random_rough" in gen.sub_terrains:
        gen.sub_terrains["random_rough"].proportion = 0.40
    if "hf_pyramid_slope" in gen.sub_terrains:
        gen.sub_terrains["hf_pyramid_slope"].proportion = 0.15
    if "hf_pyramid_slope_inv" in gen.sub_terrains:
        gen.sub_terrains["hf_pyramid_slope_inv"].proportion = 0.15
    terrain.terrain_generator = gen
    terrain.max_init_terrain_level = 4 if not play else 19

    if play:
        cfg.curriculum = {}
        twist.ranges.lin_vel_x = (3.0, 3.0)
        twist.ranges.lin_vel_y = (0.0, 0.0)
        twist.ranges.ang_vel_z = (0.0, 0.0)
        twist.heading_command = False
        twist.rel_standing_envs = 0.0
        twist.rel_atcap_envs = 1.0
        twist.rel_probe_envs = 0.0
        twist.rel_lowspeed_envs = 0.0

    return cfg
