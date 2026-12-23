"""Standing-start launch task, layered on the rolling or the gait recipe.

Hardware limits are untouched. Observation and action spaces are unchanged, so a
checkpoint warm-starts directly and the export stays a stateless final.pt: the policy
reads the launch from what it already has, the speed command against wheel speed.

Env vars:
  DARK_LAUNCH_BASE   rolling (default) or gait
  DARK_XMAX          command ceiling, m/s
  DARK_L_STANCE      weight on the crouched stance schedule; 0 means no crouch asked
  DARK_L_SPEED       weight on COM speed through the launch
  DARK_V_CAP         1 stops the speed rewards paying above the command
  DARK_L_OVER        weight on the overspeed penalty, negative
  DARK_L_VFRAC       launch commands drawn from [VFRAC*cap, cap]
  DARK_L_PROB        share of episodes that are a standing launch
  DARK_L_SET         JSON: q_set, pitch_set, v_peak, v_rise for the stance schedule
  DARK_L_ARM         share of launches preceded by the arming nudge
  DARK_L_STAND       weight on the standing pose at zero command
  DARK_L_YAW         weight on heading held since the go signal
  DARK_L_BARRIER     weight on the leg clearance barrier
  DARK_L_TRACK       weight on constant wheel track; DARK_L_TRACK_M its target, m
  DARK_L_STRIKE      self-contact force that ends the episode, N; 0 off
  DARK_L_HOLD        seconds the launch command and heading are held
  DARK_PUSH_Y        sideways shove band, m/s (0 = stock); DARK_PUSH_DT0/DT1 its interval, s
  DARK_L_LANE        weight on squared sideways offset from the launch line; DARK_L_LANE_S its horizon, s
  DARK_CONE_W        weight on sideways wheel force beyond the friction cone; DARK_CONE_MU its slope
  DARK_HIP_STANCE    weight on hip side-swing held at default while the leg is in stance
  DARK_ZERO_FRAC     share of envs with no payload; DARK_PAY_ALPHA top of the payload band (pseudo-inertia alpha)
  DARK_FLATOR        scale on the flat_orientation weight (e.g. 0.4 with stairs)
  DARK_TERRAINS      also stairs_up, stairs_down, stairs_fine (3 to 12 cm rises), slope5, slope10 (up to 5 / 10 deg) and wave
  DARK_L_HIP         weight on hip deviation; the fast gaits crossed the midline and
                     left and right wheels struck each other
  DARK_FIELD         1: field ground model (plan file 08, R3) - terrain mix flat 0.25 / grass 0.3 / bumps5 0.15 /
                     bumps10 0.1 / obstacles10 0.2 (sparse 5-10 cm blocks) unless DARK_TERRAINS is set; wheel
                     sliding friction 0.3-1.2
  DARK_FIELD_CONTACT 1: wheel contact as the evaluator's robot file (condim 6, friction 0.8 / 0.02 / 0.01, solimp
                     0.9 / 0.95 / 0.001) with all three friction coefficients randomised: sliding 0.3-1.2,
                     torsional 0.005-0.04, rolling 0.002-0.02 (rolling resistance; condim 3 had none)
  DARK_GYRO          1: realistic gyro model on the actor's body rate (plan file 06, D4; mdp/gyro_noise.py): white
                     std DARK_GYRO_SIGMA (0.015 rad/s), per-episode bias +-DARK_GYRO_BIAS (0.01), random walk step
                     DARK_GYRO_WALK (0.0003) clamped to +-0.02; replaces the stock +-0.2 rad/s uniform noise
  DARK_YAW_TRUE      1: the yaw-tracking reward uses the true heading rate, not the body z gyro (D3; mdp/drift.py)
  DARK_CRITIC_LANE   1: the critic (never the actor) also sees cross-track error and heading error against the
                     straight-command line (mdp/drift.py LaneState). Changes the critic's input width: warm-start
                     with DARK_WARM_ACTOR_ONLY=1 (rl/runner.py)
"""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg as R
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp
from mjlab.terrains import BoxFlatTerrainCfg, TerrainGeneratorCfg
from mjlab.terrains.heightfield_terrains import (HfDiscreteObstaclesTerrainCfg, HfPyramidSlopedTerrainCfg,
                                                 HfRandomUniformTerrainCfg, HfWaveTerrainCfg)

from tpkg.mjlab.tasks.velocity import mdp as _mdp  # noqa: F401
from tpkg.mjlab.tasks.velocity.mdp import gait as G
from tpkg.mjlab.tasks.velocity.mdp import launch as L
from tpkg.mjlab.tasks.velocity.mdp.terrain_hf import HfStairsCfg
from tpkg.mjlab.terrains.drop_terrain import HfDropPlatformTerrainCfg, HfDropTerrainCfg
from tpkg.mjlab.tasks.velocity.mdp import rewards as xr
from tpkg.mjlab.tasks.velocity.mdp import xgate as XG

from .gait_env_cfg import rbw1_gait_env_cfg
from .phase1_highspeed_env_cfg import rbw1_phase1_highspeed_env_cfg

WHEELS = "wheels_ground_contact"
_E = os.environ.get

# Rule book: "the robot's COM could easily vary with at least +-7 cm in x & y and
# +14 cm in z". The trunk mass band is inherited and covers the 10 kg payload.
PAYLOAD_T_XY = (-0.07, 0.07)
PAYLOAD_T_Z = (-0.03, 0.14)
HW_TILT_LIMIT = math.radians(70.0)   # hardware safety cutoff
TILT_MARGIN = math.radians(10.0)


def _set_stance() -> dict:
    """Set stance from DARK_L_SET (JSON), else the running stance."""
    raw = _E("DARK_L_SET")
    return json.loads(raw) if raw else {}


def apply_launch(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    stance = _set_stance()
    kw = {}
    if "q_set" in stance:
        kw["q_set"] = tuple(stance["q_set"])
    if "pitch_set" in stance:
        kw["pitch_set"] = float(stance["pitch_set"])
    for k in ("v_peak", "v_rise"):
        if k in stance:
            kw[k] = float(stance[k])
    term = L.LaunchCommandCfg(prob=float(_E("DARK_L_PROB", "0.8")),
                              arm_prob=float(_E("DARK_L_ARM", "0.0")),
                              hold_s=float(_E("DARK_L_HOLD", "4.0")),
                              v_frac=float(_E("DARK_L_VFRAC", "0.3")),
                              track_target=float(_E("DARK_L_TRACK_M", "0.32")),
                              gate_by_cpg=(_E("DARK_LAUNCH_FIX", "0") == "1"), **kw)
    # After twist, so the override lands on the same tick; before gait, which reads it.
    cmds = {}
    for name, c in cfg.commands.items():
        if name == "gait":
            cmds["launch"] = term
        cmds[name] = c
    cmds.setdefault("launch", term)
    cfg.commands = cmds

    # Tick-averaged contact: single samples chatter on the rolling cylinder.
    sensors = []
    for s in cfg.scene.sensors or ():
        sensors.append(dataclasses.replace(s, history_length=4) if s.name == WHEELS else s)
    if not any(s.name == "self_collision" for s in sensors):
        sensors.append(ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            fields=("found", "force"), reduce="none", num_slots=1, history_length=4))
    if float(_E("DARK_LEG_TOUCH", "0") or 0) > 0:        # T18: thigh / calf / trunk on the ground
        legs = tuple(f"{l}_{p}_collision{i}" for l in ("FL", "FR", "RL", "RR") for p, n in (("thigh", 2), ("calf", 3))
                     for i in range(1, n + 1))
        trunk = tuple(f"trunk_{p}collision" for p in ("", "front_left_", "front_right_", "rear_left_", "rear_right_"))
        sensors.append(ContactSensorCfg(
            name="leg_ground_touch",
            primary=ContactMatch(mode="geom", entity="robot", pattern=legs + trunk),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"), reduce="none", num_slots=1))
    cfg.scene.sensors = tuple(sensors)
    if play:
        return cfg

    # ---- episode: a launch, then enough cruise to hold what it built ----
    cfg.episode_length_s = float(_E("DARK_L_EP", "8.0"))

    # ---- ground: the launch happens on the flat, some roughness for robustness ----
    gen: TerrainGeneratorCfg = copy.deepcopy(cfg.scene.terrain.terrain_generator)
    def _bumps(p, h):
        return HfRandomUniformTerrainCfg(proportion=p, noise_range=(0.005, h), noise_step=0.005,
                                         downsampled_scale=0.2, horizontal_scale=0.2)
    # DARK_TERRAINS='{"flat":0.5,"grass":0.2,"bumps5":0.2,"bumps10":0.1}': shares of the farm_speed grounds
    # (grass 1.5 cm, bumps 5/10 cm as in xfarm's intake.COURSE_TERRAINS); unset keeps flat 0.7 / rough 0.3.
    # C2: riser range of the tall tiles, "lo,hi" m (unset = C1's 6-18 / 8-18 cm)
    _RISE = tuple(float(x) for x in _E("DARK_CLIMB_RISE").split(",")) if _E("DARK_CLIMB_RISE") else None
    menu = {"flat": lambda p: BoxFlatTerrainCfg(proportion=p), "random_rough": lambda p: _bumps(p, 0.05),
            "grass": lambda p: _bumps(p, 0.015), "bumps5": lambda p: _bumps(p, 0.05), "bumps10": lambda p: _bumps(p, 0.10),
            # round 8: ground that is not level, for a robot carrying a payload (slopes up to the stated deg)
            "slope5": lambda p: HfPyramidSlopedTerrainCfg(proportion=p, slope_range=(0.0, 0.0873), platform_width=2.0, horizontal_scale=0.1),
            "slope10": lambda p: HfPyramidSlopedTerrainCfg(proportion=p, slope_range=(0.0, 0.1745), platform_width=2.0, horizontal_scale=0.1),
            "wave": lambda p: HfWaveTerrainCfg(proportion=p, amplitude_range=(0.0, 0.08), num_waves=3),
            # round 8: stairs as heightfields (xfarm's gate stairs: up three, down three, repeated); rise grows with the row
            "stairs_up": lambda p: HfStairsCfg(proportion=p, size=tuple(gen.size), sign=1.0, tread=0.6, rise_range=(0.03, 0.12), horizontal_scale=0.1),
            "stairs_down": lambda p: HfStairsCfg(proportion=p, size=tuple(gen.size), sign=-1.0, tread=0.6, rise_range=(0.03, 0.12), horizontal_scale=0.1),
            "stairs_fine": lambda p: HfStairsCfg(proportion=p, size=tuple(gen.size), tread=0.4, rise_range=(0.02, 0.08), horizontal_scale=0.1),
            "stairs_steep": lambda p: HfStairsCfg(proportion=p, size=tuple(gen.size), sign=1.0, tread=0.20, rise_range=(0.04, 0.11), horizontal_scale=0.05),
            "drop": lambda p: HfDropPlatformTerrainCfg(proportion=p, min_drop=float(_E("DARK_DROP_MIN", "0.05")),
                                                       drop_height=float(_E("DARK_DROP_MAX", "0.30")), platform_size=3.0, horizontal_scale=0.2),
            "drop_cliff": lambda p: HfDropTerrainCfg(proportion=p, min_drop=float(_E("DARK_DROP_MIN", "0.05")),
                                                     drop_height=float(_E("DARK_DROP_MAX", "0.30")), runway=1.5, horizontal_scale=0.2),
            # field model (R3): sparse 5-10 cm blocks on flat ground, about one per 50 m2 of a 24 m tile
            "obstacles10": lambda p: HfDiscreteObstaclesTerrainCfg(proportion=p, obstacle_height_mode="fixed",
                                                                   obstacle_width_range=(0.3, 1.0), obstacle_height_range=(0.05, 0.10),
                                                                   num_obstacles=12, platform_width=2.0, horizontal_scale=0.1),
            # C1 (15 Nov, climbing by stepping): risers taller than the wheel radius (8.6 cm), so rolling cannot do it
            "stairs_tall": lambda p: HfStairsCfg(proportion=p, size=tuple(gen.size), sign=1.0, tread=0.6, rise_range=_RISE or (0.06, 0.18), horizontal_scale=0.1),
            "blocks_tall": lambda p: HfDiscreteObstaclesTerrainCfg(proportion=p, obstacle_height_mode="fixed",
                                                                   obstacle_width_range=(0.4, 1.2), obstacle_height_range=_RISE or (0.08, 0.18),
                                                                   num_obstacles=30, platform_width=2.0, horizontal_scale=0.1)}
    field = _E("DARK_FIELD", "0") == "1"
    default_shares = ('{"flat": 0.25, "grass": 0.3, "bumps5": 0.15, "bumps10": 0.1, "obstacles10": 0.2}' if field
                      else '{"flat": 0.7, "random_rough": 0.3}')
    shares = json.loads(_E("DARK_TERRAINS", default_shares))
    gen.sub_terrains = {k: menu[k](float(p)) for k, p in shares.items() if float(p) > 0}
    cfg.scene.terrain.terrain_generator = gen
    if _E("DARK_STRAIGHT_FRAC"):        # D3: share of exactly straight commands without the heading controller
        cfg.commands["twist"].rel_straight_envs = float(_E("DARK_STRAIGHT_FRAC"))
    if _E("DARK_CLIMB_CAP"):            # C1: robots on the tall-riser / drop tiles are commanded slowly (approach and step)
        tw0 = cfg.commands["twist"]
        climb_keys = tuple(x.strip() for x in _E("DARK_CLIMB_TERRAINS", "stairs_tall,blocks_tall").split(",") if x.strip())
        tw0.climb_terrains = tuple(k for k in gen.sub_terrains if k in climb_keys)
        tw0.climb_vx_cap = float(_E("DARK_CLIMB_CAP"))

    # ---- real-world spread the launch has to survive ----
    # Grip is not assumed. The stock band reaches 0.04, ice, where a launch has no
    # meaning and only drowns the signal; 0.3 is wet painted line.
    cfg.events["foot_friction"].params["ranges"] = (0.3, 1.2)
    if _E("DARK_FIELD_CONTACT", "0") == "1":
        col = cfg.scene.entities["robot"].collisions[0]
        key = "^[FR][LR]_wheel_collision$"                # the robot constants' wheel pattern
        col.condim = {**col.condim, key: 6}
        col.friction = {**col.friction, key: (0.8, 0.02, 0.01)}
        col.solimp = {**col.solimp, key: (0.9, 0.95, 0.001)}
        ff = cfg.events["foot_friction"].params
        ff["axes"] = [0, 1, 2]
        ff["ranges"] = {0: (0.3, 1.2), 1: (0.005, 0.04), 2: (0.002, 0.02)}
    if _E("DARK_YAW_TRUE", "0") == "1":
        from tpkg.mjlab.tasks.velocity.mdp import drift as DR
        cfg.rewards["track_ang_vel_z"].func = DR.track_heading_rate_percmd_exp
    if _E("DARK_CRITIC_LANE", "0") == "1":
        from mjlab.managers.observation_manager import ObservationTermCfg
        from tpkg.mjlab.tasks.velocity.mdp import drift as DR
        cfg.observations["critic"].terms["lane_state"] = ObservationTermCfg(func=DR.LaneState, params={})
    if _E("DARK_GYRO", "0") == "1":
        from tpkg.mjlab.tasks.velocity.mdp.gyro_noise import GyroNoiseModelCfg
        cfg.observations["actor"].terms["base_ang_vel"].noise = GyroNoiseModelCfg(
            sigma=float(_E("DARK_GYRO_SIGMA", "0.015")), bias=float(_E("DARK_GYRO_BIAS", "0.01")),
            walk=float(_E("DARK_GYRO_WALK", "0.0003")))
    b = cfg.events["base_inertia"]
    b.params = {**b.params, "t1_range": PAYLOAD_T_XY, "t2_range": PAYLOAD_T_XY, "t3_range": PAYLOAD_T_Z}
    if _E("DARK_ZERO_FRAC"):                         # round 8: share of the fleet running unloaded (stock 0.5)
        b.params = {**b.params, "zero_frac": float(_E("DARK_ZERO_FRAC"))}
    if _E("DARK_PAY_ALPHA"):                         # round 8: top of the payload (pseudo-inertia alpha) band
        b.params = {**b.params, "alpha_range": (-0.0735, float(_E("DARK_PAY_ALPHA")))}
    cfg.events["push_robot"].interval_range_s = (2.5, 5.0)
    fo = _E("DARK_FLATOR")                           # round 8: scale on the flat-orientation weight (stairs need pitch)
    if fo and "flat_orientation" in cfg.rewards:
        cfg.rewards["flat_orientation"].weight *= float(fo)
    py = float(_E("DARK_PUSH_Y", "0.0"))             # round 7: sideways shove, m/s (0 = the stock band)
    if py > 0.0:
        cfg.events["push_robot"].interval_range_s = (float(_E("DARK_PUSH_DT0", "1.5")), float(_E("DARK_PUSH_DT1", "3.5")))
        cfg.events["push_robot"].params["velocity_range"] = {**cfg.events["push_robot"].params["velocity_range"], "y": (-py, py)}

    # ---- do not reward the hop away only to lose the robot ----
    cfg.terminations["tilt"] = TerminationTermCfg(
        func=mjlab_mdp.bad_orientation, params={"limit_angle": HW_TILT_LIMIT - TILT_MARGIN})

    # ---- rewards ----
    r = cfg.rewards
    ls_params: dict = {"cap_to_go": _E("DARK_V_CAP", "0") == "1"}
    if _E("DARK_L_VNORM"):
        ls_params["v_norm"] = float(_E("DARK_L_VNORM"))
    r["launch_speed"] = R(func=L.launch_speed, weight=float(_E("DARK_L_SPEED", "4.0")),
                          params=ls_params)
    if _E("DARK_V_CAP", "0") == "1":
        # The speed rewards must peak at the command or the stick means nothing.
        prog_kw: dict = {"cap_to_command": True}
        if _E("DARK_PROG_MARGIN"):
            prog_kw["cap_margin"] = float(_E("DARK_PROG_MARGIN"))
        r["directional_progress"].params = {**r["directional_progress"].params, **prog_kw}
    if _E("DARK_X_LIN_SCALE") and "track_lin_vel_x_lin" in r:
        r["track_lin_vel_x_lin"].params = {**r["track_lin_vel_x_lin"].params,
                                           "scale": float(_E("DARK_X_LIN_SCALE"))}
    if _E("DARK_X_LIN_W") and "track_lin_vel_x_lin" in r:
        r["track_lin_vel_x_lin"].weight = float(_E("DARK_X_LIN_W"))
    over = float(_E("DARK_L_OVER", "0.0"))
    if over != 0.0:
        over_params = {"margin": float(_E("DARK_L_OVER_MARGIN"))} if _E("DARK_L_OVER_MARGIN") else {}
        r["overspeed"] = R(func=L.overspeed, weight=over, params=over_params)
    if float(_E("DARK_LEG_TOUCH", "0") or 0) > 0:
        from tpkg.mjlab.tasks.velocity.mdp import brake as _BK
        r["leg_ground_touch"] = R(func=_BK.leg_ground_touch, weight=-float(_E("DARK_LEG_TOUCH")),
                                  params={"sensor_name": "leg_ground_touch"})
    r["launch_support"] = R(func=L.launch_support, weight=-3.0, params={})
    r["launch_front_load"] = R(func=L.launch_front_load, weight=-1.5, params={"sensor_name": WHEELS})
    r["launch_grip_balance"] = R(func=L.launch_grip_balance, weight=-1.5, params={"sensor_name": WHEELS})
    r["launch_pitch"] = R(func=L.launch_pitch, weight=-1.0, params={})
    r["launch_slip"] = R(func=L.launch_slip, weight=-1.0, params={"sensor_name": WHEELS})
    r["launch_jerk"] = R(func=L.launch_jerk, weight=-0.2, params={})
    if float(_E("DARK_L_LANE", "0.0")) != 0.0:
        r["launch_lane"] = R(func=L.launch_lane, weight=float(_E("DARK_L_LANE", "0.0")), params={})
    if float(_E("DARK_CONE_W", "0.0")) != 0.0:
        r["wheel_friction_cone"] = R(func=G.wheel_friction_cone, weight=float(_E("DARK_CONE_W", "0.0")),
                                     params={"sensor_name": WHEELS, "mu": float(_E("DARK_CONE_MU", "0.35"))})
    if float(_E("DARK_HIP_STANCE", "0.0")) != 0.0:
        r["hip_stance_hold"] = R(func=G.hip_stance_hold, weight=float(_E("DARK_HIP_STANCE", "0.0")), params={})
    r["launch_heading"] = R(func=L.launch_heading, weight=float(_E("DARK_L_YAW", "-0.5")), params={})
    r["launch_stand_pose"] = R(func=L.launch_stand_pose, weight=float(_E("DARK_L_STAND", "2.0")), params={})
    stance_w = float(_E("DARK_L_STANCE", "0.0"))
    if stance_w > 0.0:
        r["launch_stance"] = R(func=L.launch_stance, weight=stance_w, params={})
    if float(_E("DARK_TERM_W", "0")) != 0.0:     # penalty on falls (not on timeouts); none existed before (W audit, 14 Nov)
        from mjlab.envs.mdp.rewards import is_terminated
        r["termination"] = R(func=is_terminated, weight=float(_E("DARK_TERM_W")), params={})
    r["self_collisions"] = R(func=mjlab_mdp.self_collision_cost, weight=-1.0,
                             params={"sensor_name": "self_collision"})
    if "joint_deviation_hip" in r:
        r["joint_deviation_hip"].weight = float(_E("DARK_L_HIP", "-0.3"))

    if float(_E("DARK_STUMBLE", "0")) != 0.0:     # C1: wheel pushing into a riser instead of stepping over it
        from tpkg.mjlab.tasks.velocity.mdp.climb import wheel_stumble
        r["wheel_stumble"] = R(func=wheel_stumble, weight=-float(_E("DARK_STUMBLE")), params={"sensor_name": WHEELS})
    r["leg_barrier"] = R(func=L.leg_barrier, weight=float(_E("DARK_L_BARRIER", "-0.5")), params={})
    r["leg_track"] = R(func=L.leg_track, weight=float(_E("DARK_L_TRACK", "1.0")), params={})
    if float(_E("DARK_L_ARM", "0.0")) > 0.0:
        r["launch_arm_hold"] = R(func=L.launch_arm_hold, weight=float(_E("DARK_L_ARMHOLD", "-2.0")), params={})
    strike = float(_E("DARK_L_STRIKE", "50.0"))
    if strike > 0.0:
        cfg.terminations["self_strike"] = TerminationTermCfg(
            func=L.self_contact_strike, params={"force": strike})

    # ---- round 5: xfarm v1.2.2 gate and score (all off unless set; see mdp/xgate.py) ----
    legs = SceneEntityCfg("robot", joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"))
    wheels = SceneEntityCfg("robot", joint_names=(".*_wheel_joint",))
    u0 = float(_E("DARK_X_U0", "0.75"))                 # gate trips at 0.80; shoulder starts below it
    for name, w, a in (("x_torque_legs", float(_E("DARK_X_TORQUE", "0.0")), legs),
                       ("x_torque_wheels", float(_E("DARK_X_TORQUE_WHEEL", "0.0")), wheels)):
        if w > 0.0:
            r[name] = R(func=xr.torque_reserve, weight=-w, params={"u0": u0, "asset_cfg": a})
    if float(_E("DARK_X_SPEED", "0.0")) > 0.0:          # leg joint speed past 0.85 of no-load
        r["x_leg_speed"] = R(func=xr.joint_velocity_reserve, weight=-float(_E("DARK_X_SPEED")),
                             params={"u0": float(_E("DARK_X_SPEED_U0", "0.85")), "asset_cfg": legs,
                                     "max_excess": 0.5})
    if float(_E("DARK_X_LANE", "0.0")) > 0.0:
        r["x_lane"] = R(func=XG.LaneKeep, weight=-float(_E("DARK_X_LANE")),   # F2: e0 cross-track scale (m), s0 sideslip (m/s)
                        params={"e0": float(_E("DARK_X_LANE_E0", "1.0")), "s0": float(_E("DARK_X_LANE_S0", "0.10")),
                                "v_on": float(_E("DARK_X_LANE_VON", "1.0")), "h0": float(_E("DARK_X_LANE_H0", "0.0"))})
    if float(_E("DARK_X_REL", "0.0")) > 0.0:
        r["x_rel_track"] = R(func=XG.rel_track_x, weight=-float(_E("DARK_X_REL")), params={})
    tw = cfg.commands["twist"]                          # xfarm sweeps reverse, strafe and turn
    if _E("DARK_TURN_FRAC"):                            # T18 turn lane (mdp/commands.py)
        tw.rel_turn_envs = float(_E("DARK_TURN_FRAC"))
    if _E("DARK_YAW_STD_MAX"):                          # T18 wider yaw kernel (was 0.25 rad/s)
        r["track_ang_vel_z"].params = {**r["track_ang_vel_z"].params, "std_max": float(_E("DARK_YAW_STD_MAX"))}
    if _E("DARK_YAW_STD_K"):                            # kernel std = clip(k |wz|, min, max); k was 0.4, so std never
        r["track_ang_vel_z"].params = {**r["track_ang_vel_z"].params, "k": float(_E("DARK_YAW_STD_K"))}   # passed 0.4
    from ...mdp import drift as _DR                     # (NOT DARK_YAW_K: that name is the heading controller gain)
    if float(_E("DARK_YAW_LIN_W", "0") or 0) > 0:       # linear yaw term on turn commands
        r["track_ang_vel_z_lin"] = R(func=_DR.track_heading_rate_lin, weight=float(_E("DARK_YAW_LIN_W")),
                                     params={"command_name": "twist", "scale": float(_E("DARK_YAW_LIN_SCALE", "1.5"))})
    _settle = float(_E("DARK_STRAIGHT_SETTLE", "0.5"))
    if float(_E("DARK_WHEEL_EQ", "0") or 0) > 0:        # left-right wheel target equality on straight commands
        r["wheel_lr_eq"] = R(func=_DR.wheel_lr_eq, weight=-float(_E("DARK_WHEEL_EQ")), params={"settle_s": _settle})
    if float(_E("DARK_STRAIGHT_YAW", "0") or 0) > 0:    # squared true heading rate on straight commands
        r["straight_yaw"] = R(func=_DR.straight_yaw_l2, weight=-float(_E("DARK_STRAIGHT_YAW")),
                              params={"settle_s": _settle})
    smooth_p = float(_E("DARK_SMOOTH_P", "0") or 0.0)
    if smooth_p > 0.0:
        leg_v0 = float(_E("DARK_SMOOTH_LEG_V0", "2.5"))
        leg_smin = float(_E("DARK_SMOOTH_LEG_SMIN", "0.2"))
        whl_v0 = float(_E("DARK_SMOOTH_WHEEL_V0", "3.5"))
        whl_p = float(_E("DARK_SMOOTH_WHEEL_P", "1.0"))
        whl_smin = float(_E("DARK_SMOOTH_WHEEL_SMIN", "0.5"))
        for _tn in ("action_rate", "smoothness"):
            if _tn in r:
                r[_tn].params = {**r[_tn].params, "speed_scale_v0": leg_v0, "speed_scale_p": smooth_p,
                                 "speed_scale_min": leg_smin, "command_name": "twist"}
        for _tn in ("wheel_action_rate", "wheel_action_smoothness"):
            if _tn in r:
                r[_tn].params = {**r[_tn].params, "speed_scale_v0": whl_v0, "speed_scale_p": whl_p,
                                 "speed_scale_min": whl_smin, "command_name": "twist"}
    if _E("DARK_MERGED_DRIFT", "0") == "1":
        for _drop in ("x_lane", "launch_heading", "straight_yaw"):
            r.pop(_drop, None)
        if "off_direction" in r:
            r["off_direction"].params = {**r["off_direction"].params, "lateral_scale": 0.0}
        r["merged_drift"] = R(
            func=_DR.MergedDrift,
            weight=float(_E("DARK_MERGED_DRIFT_W", "-0.40")),
            params={
                "settle_s": _settle,
                "theta_e": float(_E("DARK_DRIFT_THETA", "0.025")),
                "d0": float(_E("DARK_DRIFT_D0", "2.0")),
                "h0": float(_E("DARK_DRIFT_H0", "0.05")),
                "e_max": float(_E("DARK_DRIFT_EMAX", "1.0")),
            },
        )
    if float(_E("DARK_BRAKE_PITCH", "0") or 0) > 0:     # pitch and pitch rate while slowing down
        from ...mdp import brake as _BKP
        r["brake_pitch"] = R(func=_BKP.brake_pitch, weight=-float(_E("DARK_BRAKE_PITCH")), params={})
    if _E("DARK_TURN_PURE_FRAC"):
        tw.turn_pure_frac = float(_E("DARK_TURN_PURE_FRAC"))
    if _E("DARK_STAND_TO_TURN"):
        tw.rel_stand_to_turn = float(_E("DARK_STAND_TO_TURN"))
    if _E("DARK_STOP_FRAC"):
        tw.rel_stop_envs = float(_E("DARK_STOP_FRAC"))
    if _E("DARK_STOP_VX"):
        tw.stop_vx_min = float(_E("DARK_STOP_VX"))
    if _E("DARK_X_VY"):
        tw.ranges.lin_vel_y = (-float(_E("DARK_X_VY")), float(_E("DARK_X_VY")))
    if _E("DARK_X_WZ"):
        tw.ranges.ang_vel_z = (-float(_E("DARK_X_WZ")), float(_E("DARK_X_WZ")))
    if _E("DARK_TW_RS"):                                  # "lo,hi" seconds between twist resamples (T-fix-5)
        lo, hi = (float(x) for x in _E("DARK_TW_RS").split(","))
        tw.resampling_time_range = (lo, hi)
    if _E("DARK_X_STAND"):
        tw.rel_standing_envs = float(_E("DARK_X_STAND"))

    # ---- curriculum: keep terrain, log the launch ----
    cur = {"terrain_levels": cfg.curriculum["terrain_levels"],
           "launch_log": CurriculumTermCfg(func=L.launch_log, params={})}
    if "speed_levels" in cfg.curriculum and _E("DARK_LAUNCH_BASE", "rolling") == "gait":
        cur["speed_levels"] = cfg.curriculum["speed_levels"]
        if _E("DARK_X_VXMIN"):
            cur["speed_levels"].params = {**cur["speed_levels"].params, "x_reverse": float(_E("DARK_X_VXMIN"))}
    cfg.curriculum = cur
    return cfg


def rbw1_launch_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    if _E("DARK_LAUNCH_BASE", "rolling") == "gait":
        cfg = rbw1_gait_env_cfg(play=play)
    else:
        cfg = rbw1_phase1_highspeed_env_cfg(play=play)
        cap = float(_E("DARK_XMAX", "3.5"))
        tw = cfg.commands["twist"]
        tw.ranges.lin_vel_x = (-0.5, cap)
        tw.ranges.lin_vel_y = (-0.5, 0.5)
        tw.ranges.ang_vel_z = (-0.5, 0.5)
        tw.rel_standing_envs = 0.10
        tw.rel_atcap_envs = 0.50
        pose = cfg.commands["base_pose"]
        pose.ranges.height = (0.0, 0.0)
        pose.ranges.pitch = (0.0, 0.0)
        pose.ranges.roll = (0.0, 0.0)
        pose.rel_default_envs = 1.0
    return apply_launch(cfg, play=play)
