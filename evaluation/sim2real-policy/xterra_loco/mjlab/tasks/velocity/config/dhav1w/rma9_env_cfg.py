"""RMA9: RMA7 recipe with a benchmark-driven command mix (lateral / yaw / standing emphasised), all knobs via env vars.

The RMA7 mix gives only ~30 % of envs a general (vx, vy, wz) command, so sideways and yaw were barely trained (the
checkpoint ignored vy and could not turn left). These knobs let the auto loop rebalance it.
"""
from __future__ import annotations
import os
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.tracking.mdp.rewards import self_collision_cost
from xterra_loco.mjlab.tasks.velocity.mdp import rma6_rewards as r6
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rma7_env_cfg import dhav1w_rma7_env_cfg


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def dhav1w_rma9_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_rma7_env_cfg(play=play)
    t = cfg.commands["twist"]
    t.rel_forward_envs = _f("R9_FWD", 0.05)        # forward-only envs (RMA7: 0.20)
    t.rel_atcap_envs = _f("R9_ATCAP", 0.15)        # envs held near the speed cap (RMA7: 0.30)
    t.rel_heading_envs = _f("R9_HEADING", 0.25)    # heading-control envs overwrite wz (RMA7: 0.50)
    t.rel_lowspeed_envs = _f("R9_LOW", 0.25)
    t.rel_probe_envs = _f("R9_PROBE", 0.10)
    vy, wz = _f("R9_VY", 1.0), _f("R9_WZ", 1.5)
    t.ranges.lin_vel_y = (-vy, vy)
    t.ranges.ang_vel_z = (-wz, wz)

    # Self-collision: the base env removed these sensors, so RMA7/8 never saw any self-contact signal and the
    # evaluator's gate (any robot-vs-robot contact fails) caught hundreds of steps per run. Re-add sensor, cost, stop.
    sc = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
        fields=("found", "force"), reduce="none", num_slots=1, history_length=4)
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (sc,)
    sw = _f("R9_SELF_W", 2.0)
    if sw > 0:
        cfg.rewards["self_collisions"] = RewardTermCfg(
            func=self_collision_cost, weight=-sw, params={"sensor_name": "self_collision", "force_threshold": 1.0})
    if _f("R9_SELF_TERM", 1.0) > 0:
        cfg.terminations["self_collision"] = TerminationTermCfg(
            func=r6.self_collision_hit, params={"sensor_name": "self_collision", "force_threshold": 1.0})
    # Sideways: the RMA7 recipe never learned strafing (high vy reward comes from "stay still when vy=0"); scale its weight.
    vyw = _f("R9_VY_W", 1.0)
    for k in ("track_lin_vel_y", "track_lin_vel_y_lin"):
        if k in cfg.rewards and vyw != 1.0:
            cfg.rewards[k].weight = cfg.rewards[k].weight * vyw
    # Yaw: scale the yaw-rate tracking reward (full benchmark randomisation weakened yaw tracking)
    wzw = _f("R9_WZ_W", 1.0)
    if wzw != 1.0 and "track_ang_vel_z" in cfg.rewards:
        cfg.rewards["track_ang_vel_z"].weight = cfg.rewards["track_ang_vel_z"].weight * wzw
    # Leg crossing: widen the margin so it is stopped before the legs touch (evaluator saw rear stances pinched at ~0.14 m).
    tww = cfg.rewards.get("wheel_track_width")
    if tww is not None:
        tww.weight = -_f("R9_TRACK_W", 20.0)
        tww.params = {**tww.params, "min_sep": _f("R9_TRACK_SEP", 0.20)}
    lc = cfg.terminations.get("leg_crossing")
    if lc is not None:
        lc.params = {**lc.params, "min_sep": _f("R9_CROSS_SEP", 0.08)}
    if _f("R9_DR", 0.0) > 0 and not play:   # the play env has no randomisation events
        _benchmark_dr(cfg)
    return cfg


def _benchmark_dr(cfg: ManagerBasedRlEnvCfg) -> None:
    """Randomise every sim2real gap of the Policy Benchmark PDF (sections 4 and 7) over its training ranges.

    Already present in RMA7/8: payload -1..12 kg, CoM, supply voltage, torque constant, kp, wheel loop gain.
    Added here: command delay (legs 0-40 ms, wheels 0-20 ms), observation delay 0-20 ms, friction 0.04-1.5,
    lateral pushes up to 1.2 m/s every 1-1.5 s, kd x0.75-1.25, joint friction (hip/thigh 0.05-0.4, calf 0.1-0.8 N m),
    joint damping x0.5-2, rotor inertia x0.8-1.2, link mass x0.9-1.1, wheel radius +-2 % per wheel, and rolling
    resistance (emulated as a wheel-joint friction torque 0.04-0.4 N m = coefficient 0.006-0.058 x robot weight/4 x
    wheel radius, because the wheel contact is condim 3 and has no rolling-friction component)."""
    import copy
    from mjlab.envs.mdp import dr
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    # command delay: physics substeps of 5 ms (200 Hz): legs 0-8 (40 ms), wheels 0-4 (20 ms)
    acts = cfg.scene.entities["robot"].articulation.actuators
    new = []
    for a in acts:
        a = copy.copy(a)
        wheel = any("wheel" in n for n in a.target_names_expr)
        a.delay_min_lag, a.delay_max_lag, a.delay_update_period = 0, (4 if wheel else 8), 0
        new.append(a)
    cfg.scene.entities["robot"].articulation.actuators = tuple(new)
    # observation delay 0-20 ms = 0-1 policy steps on the sensor terms
    for k in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
        t = cfg.observations["actor"].terms.get(k)
        if t is not None:
            t.delay_min_lag, t.delay_max_lag = 0, 1
    # friction and pushes
    ff = cfg.events["foot_friction"]; ff.params = {**ff.params, "ranges": (0.04, 1.5)}
    pr = cfg.events["push_robot"]
    vr = dict(pr.params["velocity_range"]); vr["x"] = (-1.2, 1.2); vr["y"] = (-1.2, 1.2)
    pr.params = {**pr.params, "velocity_range": vr}; pr.interval_range_s = (1.0, 1.5)
    R = lambda **kw: SceneEntityCfg("robot", **kw)
    E = lambda fn, **params: EventTermCfg(func=fn, mode="startup", params=params)
    ev = cfg.events
    ev["dr_kd"] = E(dr.pd_gains, kp_range=(1.0, 1.0), kd_range=(0.75, 1.25), asset_cfg=R(joint_names=(".*",)))
    ev["dr_fric_hipthigh"] = E(dr.joint_friction, ranges=(0.05, 0.4), operation="abs", asset_cfg=R(joint_names=(".*_hip_joint", ".*_thigh_joint")))
    ev["dr_fric_calf"] = E(dr.joint_friction, ranges=(0.1, 0.8), operation="abs", asset_cfg=R(joint_names=(".*_calf_joint",)))
    ev["dr_rolling_resistance"] = E(dr.joint_friction, ranges=(0.04, 0.4), operation="abs", asset_cfg=R(joint_names=(".*_wheel_joint",)))
    ev["dr_damping"] = E(dr.joint_damping, ranges=(0.5, 2.0), operation="scale", asset_cfg=R(joint_names=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")))
    ev["dr_armature"] = E(dr.joint_armature, ranges=(0.8, 1.2), operation="scale", asset_cfg=R(joint_names=(".*",)))
    ev["dr_link_mass"] = E(dr.body_mass, ranges=(0.9, 1.1), operation="scale", asset_cfg=R(body_names=(".*_hip_link", ".*_thigh_link", ".*_calf_link", ".*_wheel")))
    ev["dr_wheel_radius"] = E(dr.geom_size, ranges=(0.98, 1.02), operation="scale", axes=[0], asset_cfg=R(geom_names=("^[FR][LR]_wheel_collision$",)))
