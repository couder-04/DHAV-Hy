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
  DARK_L_HIP         weight on hip deviation; the fast gaits crossed the midline and
                     left and right wheels struck each other
  DARK_BRAKE         1: controlled stop. The speed rewards follow a decelerating reference and a share of
                     episodes is told to stop from speed; DARK_BRAKE_* and the reasoning are in mdp/brake.py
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
from mjlab.terrains.heightfield_terrains import HfRandomUniformTerrainCfg

from xterra_loco.mjlab.tasks.velocity import mdp as _mdp  # noqa: F401
from xterra_loco.mjlab.tasks.velocity.mdp import brake as B
from xterra_loco.mjlab.tasks.velocity.mdp import launch as L
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp import xgate as XG

from .gait_env_cfg import dhav1w_gait_env_cfg
from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg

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
                              track_target=float(_E("DARK_L_TRACK_M", "0.32")), **kw)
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
    menu = {"flat": lambda p: BoxFlatTerrainCfg(proportion=p), "random_rough": lambda p: _bumps(p, 0.05),
            "grass": lambda p: _bumps(p, 0.015), "bumps5": lambda p: _bumps(p, 0.05), "bumps10": lambda p: _bumps(p, 0.10)}
    shares = json.loads(_E("DARK_TERRAINS", '{"flat": 0.7, "random_rough": 0.3}'))
    gen.sub_terrains = {k: menu[k](float(p)) for k, p in shares.items() if float(p) > 0}
    cfg.scene.terrain.terrain_generator = gen

    # ---- real-world spread the launch has to survive ----
    # Grip is not assumed. The stock band reaches 0.04, ice, where a launch has no
    # meaning and only drowns the signal; 0.3 is wet painted line.
    cfg.events["foot_friction"].params["ranges"] = (0.3, 1.2)
    b = cfg.events["base_inertia"]
    b.params = {**b.params, "t1_range": PAYLOAD_T_XY, "t2_range": PAYLOAD_T_XY, "t3_range": PAYLOAD_T_Z}
    cfg.events["push_robot"].interval_range_s = (2.5, 5.0)

    # ---- do not reward the hop away only to lose the robot ----
    cfg.terminations["tilt"] = TerminationTermCfg(
        func=mjlab_mdp.bad_orientation, params={"limit_angle": HW_TILT_LIMIT - TILT_MARGIN})

    # ---- rewards ----
    r = cfg.rewards
    r["launch_speed"] = R(func=L.launch_speed, weight=float(_E("DARK_L_SPEED", "4.0")),
                          params={"cap_to_go": _E("DARK_V_CAP", "0") == "1"})
    if _E("DARK_V_CAP", "0") == "1":
        # The speed rewards must peak at the command or the stick means nothing.
        r["directional_progress"].params = {**r["directional_progress"].params, "cap_to_command": True}
    over = float(_E("DARK_L_OVER", "0.0"))
    if over != 0.0:
        r["overspeed"] = R(func=L.overspeed, weight=over, params={})
    r["launch_support"] = R(func=L.launch_support, weight=-3.0, params={})
    r["launch_front_load"] = R(func=L.launch_front_load, weight=-1.5, params={"sensor_name": WHEELS})
    r["launch_grip_balance"] = R(func=L.launch_grip_balance, weight=-1.5, params={"sensor_name": WHEELS})
    r["launch_pitch"] = R(func=L.launch_pitch, weight=-1.0, params={})
    r["launch_slip"] = R(func=L.launch_slip, weight=-1.0, params={"sensor_name": WHEELS})
    r["launch_jerk"] = R(func=L.launch_jerk, weight=-0.2, params={})
    r["launch_heading"] = R(func=L.launch_heading, weight=float(_E("DARK_L_YAW", "-0.5")), params={})
    r["launch_stand_pose"] = R(func=L.launch_stand_pose, weight=float(_E("DARK_L_STAND", "2.0")), params={})
    stance_w = float(_E("DARK_L_STANCE", "0.0"))
    if stance_w > 0.0:
        r["launch_stance"] = R(func=L.launch_stance, weight=stance_w, params={})
    r["self_collisions"] = R(func=mjlab_mdp.self_collision_cost, weight=-1.0,
                             params={"sensor_name": "self_collision"})
    if "joint_deviation_hip" in r:
        r["joint_deviation_hip"].weight = float(_E("DARK_L_HIP", "-0.3"))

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
        r["x_lane"] = R(func=XG.LaneKeep, weight=-float(_E("DARK_X_LANE")), params={})
    if float(_E("DARK_X_REL", "0.0")) > 0.0:
        r["x_rel_track"] = R(func=XG.rel_track_x, weight=-float(_E("DARK_X_REL")), params={})
    tw = cfg.commands["twist"]                          # xfarm sweeps reverse, strafe and turn
    if _E("DARK_X_VY"):
        tw.ranges.lin_vel_y = (-float(_E("DARK_X_VY")), float(_E("DARK_X_VY")))
    if _E("DARK_X_WZ"):
        tw.ranges.ang_vel_z = (-float(_E("DARK_X_WZ")), float(_E("DARK_X_WZ")))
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
    if _E("DARK_BRAKE", "0") == "1":               # controlled stop, off unless set (mdp/brake.py)
        B.apply_brake(cfg)
    return cfg


def dhav1w_launch_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    if _E("DARK_LAUNCH_BASE", "rolling") == "gait":
        cfg = dhav1w_gait_env_cfg(play=play)
    else:
        cfg = dhav1w_phase1_highspeed_env_cfg(play=play)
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
