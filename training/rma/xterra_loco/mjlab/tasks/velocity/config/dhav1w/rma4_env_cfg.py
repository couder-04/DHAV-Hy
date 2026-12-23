"""RMA4: diagonal phase clock + CPG leg prior on top of RMA3."""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfgs import AXLE_SITES
from xterra_loco.mjlab.tasks.velocity.mdp import rma4_rewards as r4

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma3_env_cfg import (
    WHEEL_ROLL_ASPHALT,
    dhav1w_rma3_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.rma4_actions import CPGPositionActionCfg

_LEGS = ("FL", "FR", "RL", "RR")
_PHASE = {"FL": 0.0, "RR": 0.0, "FR": math.pi, "RL": math.pi}


def dhav1w_rma4_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_rma3_env_cfg(mode="reward", play=play)
    for leg in _LEGS:
        name = f"Pos_{leg}"
        old = cfg.actions[name]
        cfg.actions[name] = CPGPositionActionCfg(
            entity_name=old.entity_name,
            actuator_names=old.actuator_names,
            scale=old.scale,
            offset=old.offset,
            preserve_order=old.preserve_order,
            clip=old.clip,
            use_default_offset=old.use_default_offset,
            leg=leg,
            phase_offset=_PHASE[leg],
            f0=1.5,
            kf=0.4,
            f_min=1.5,
            f_max=4.0,
            v0=3.0,
            v_on=3.0,
            v_off=3.6,
            amp_thigh=0.15,
            amp_thigh_k=0.10,
            amp_thigh_max=0.50,
            amp_calf=0.10,
            amp_calf_k=0.08,
            amp_calf_max=0.35,
            calf_lag=0.20,
        )

    # ---- high-speed stability / lateral drift ----
    cfg.rewards["lateral_velocity"] = RewardTermCfg(
        func=r4.lateral_velocity_penalty,
        weight=-2.0,
        params={"command_name": "twist", "v_start": 2.5, "v_end": 3.5},
    )
    cfg.rewards["slip_excess"] = RewardTermCfg(
        func=r4.slip_excess,
        weight=-0.10,
        params={
            "sensor_name": "wheels_ground_contact",
            "command_name": "twist",
            "v_start": 3.0,
            "v_end": 3.6,
            "deadband": 0.35,
        },
    )
    cfg.rewards["high_speed_com"] = RewardTermCfg(
        func=r4.high_speed_com,
        weight=-0.50,
        params={
            "sensor_name": "wheels_ground_contact",
            "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES),
            "command_name": "twist",
            "v_start": 3.0,
            "v_end": 3.6,
            "alpha": 0.05,
            "safety_margin": 0.02,
        },
    )
    cfg.rewards["phase_contact"] = RewardTermCfg(
        func=r4.phase_contact,
        weight=0.10,
        params={
            "sensor_name": "wheels_ground_contact",
            "command_name": "twist",
            "v_start": 3.0,
            "v_end": 3.6,
            "duty": 0.50,
        },
    )

    # stronger lateral / yaw / attitude pressure at speed
    for name, weight in (
        ("track_lin_vel_y", 2.0),
        ("track_ang_vel_z", 2.5),
        ("off_direction", -1.0),
        ("ang_vel_xy", -0.15),
        ("flat_orientation", -3.0),
        ("base_height", -4.0),
    ):
        term = cfg.rewards.get(name)
        if term is not None:
            term.weight = weight
    # higher top-speed envelope
    tr = cfg.curriculum.get("speed_levels")
    if tr is not None:
        tr.params = {"command_name": "twist", "x_min": 3.0, "x_max": 5.0,
                     "ramp_steps": 48_000}
    for name in ("track_lin_vel_x", "track_avg_lin_vel_xy", "directional_progress"):
        term = cfg.rewards.get(name)
        if term is not None and "std_max" in term.params:
            term.params = {**term.params, "std_max": 2.0 if name == "track_lin_vel_x" else 1.4}
        if term is not None and name == "directional_progress":
            term.params = {**term.params, "max_progress_rate": 5.0}
    over = cfg.rewards.get("overspeed")
    if over is not None:
        over.params = {**over.params, "margin": 0.60}

    return cfg
