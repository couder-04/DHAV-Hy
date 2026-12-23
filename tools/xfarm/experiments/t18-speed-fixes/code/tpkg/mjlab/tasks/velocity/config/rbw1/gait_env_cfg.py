"""CPG-driven trot-to-gallop task on mild ground. Hardware limits are untouched."""
from __future__ import annotations

import copy
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg as R
from mjlab.terrains import TerrainGeneratorCfg
from mjlab.terrains.heightfield_terrains import HfRandomUniformTerrainCfg
from mjlab.terrains import BoxFlatTerrainCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp

from tpkg.mjlab.tasks.velocity import mdp as _mdp  # noqa: F401
from tpkg.mjlab.tasks.velocity.mdp import gait as G

from .phase1_highspeed_env_cfg import rbw1_phase1_highspeed_env_cfg

WHEELS = "wheels_ground_contact"
_E = os.environ.get


def rbw1_gait_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    x_max = float(_E("DARK_XMAX", "5.0"))
    x_start = float(_E("DARK_XMIN", "1.5"))
    cfg = rbw1_phase1_highspeed_env_cfg(play=play)

    # ---- CPG ----
    cfg.commands["gait"] = G.CpgCommandCfg(
        delta=float(_E("DARK_DELTA", "0.08")),
        clearance=float(_E("DARK_CLEAR", "0.06")),
        freq_scale=float(_E("DARK_FSCALE", "1.0")),
        zdrop=float(_E("DARK_ZDROP", "0.0")),
        stroke=float(_E("DARK_STROKE", "1.0")),
        tau_stance=float(_E("DARK_TAU_ST", "3.0")),
        wheel_law=float(_E("DARK_WHEEL_LAW", "1.0")),
        rotary=float(_E("DARK_ROTARY", "0.0")),
        yaw_k=float(_E("DARK_YAW_K", "0.0")),
        yaw_i=float(_E("DARK_YAW_I", "0.0")),
        hip_adduct=float(_E("DARK_HIP_LIM", "0.0")),
        accel=float(_E("DARK_CPG_ACCEL", "2.5")),
        wheel_kd=float(_E("DARK_WHEEL_KD", "0.5")),   # must match the wheel actuator kd (launch torque lead = tau / kd)
        accel_launch=float(_E("DARK_CPG_LAUNCH", "0.0")),
        v_release=float(_E("DARK_CPG_RELEASE", "2.5")),
        b_max=float(_E("DARK_B_MAX", "3.5")),
        wheel_lead=float(_E("DARK_CPG_WHEEL_LEAD", "0.0")),
    )
    gait_term = ObservationTermCfg(func=mjlab_mdp.generated_commands,
                                   params={"command_name": "gait"})
    cfg.observations["actor"].terms["gait"] = gait_term
    cfg.observations["critic"].terms["gait"] = copy.deepcopy(gait_term)
    for leg, name in enumerate(("FL", "FR", "RL", "RR")):
        cfg.actions[f"Pos_{name}"] = G.upgrade_action(cfg.actions[f"Pos_{name}"], leg)
        cfg.actions[f"Vel_{name}"] = G.upgrade_action(cfg.actions[f"Vel_{name}"], leg)

    import inspect
    for _name, _t in cfg.observations["critic"].terms.items():
        if inspect.isfunction(_t.func):
            _t.func = G.nan_guarded(_t.func, _name)

    # ---- speed: forward and straight, nominal posture ----
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-0.5, x_start)
    twist.ranges.lin_vel_y = (-0.5, 0.5)
    twist.ranges.ang_vel_z = (-0.5, 0.5)
    twist.rel_standing_envs = 0.10
    twist.rel_atcap_envs = 0.50
    # H2 (speed hole, 15 Nov): share pinned at the cap and the width of that lane. Unset = unchanged.
    if _E("DARK_ATCAP"):
        twist.rel_atcap_envs = float(_E("DARK_ATCAP"))
    if _E("DARK_ATCAP_BAND"):
        twist.atcap_band_frac = float(_E("DARK_ATCAP_BAND"))
    if _E("DARK_STRAFE_FRAC"):          # S1 (strafe lane, 15 Nov): share of envs with a slow strafe command
        twist.rel_strafe_envs = float(_E("DARK_STRAFE_FRAC"))
    pose = cfg.commands["base_pose"]
    pose.ranges.height = (0.0, 0.0)
    pose.ranges.pitch = (0.0, 0.0)
    pose.ranges.roll = (0.0, 0.0)
    pose.rel_default_envs = 1.0

    # ---- ground: flat plus mild roughness, gait first ----
    gen: TerrainGeneratorCfg = copy.deepcopy(cfg.scene.terrain.terrain_generator)
    gen.sub_terrains = {
        "flat": BoxFlatTerrainCfg(proportion=0.7),
        "random_rough": HfRandomUniformTerrainCfg(
            proportion=0.3, noise_range=(0.005, 0.05), noise_step=0.005,
            downsampled_scale=0.2, horizontal_scale=0.2),
    }
    if play:
        gen.num_rows = 5
    cfg.scene.terrain.terrain_generator = gen
    if play:
        return cfg

    # ---- rewards ----
    r = cfg.rewards
    track_k = float(_E("DARK_TRACK_K", "1.0"))   # <1 tightens the kernel: speed follows the stick
    for name, std in (("track_lin_vel_x", 0.4), ("track_avg_lin_vel_xy", 0.27)):
        if name in r:
            r[name].params = {**r[name].params, "std_max": std * x_max * track_k}
            if _E("DARK_TRACK_KREL"):   # H1 (speed hole, 15 Nov): relative kernel width std = k|cmd|; unset = 0.4
                r[name].params = {**r[name].params, "k": float(_E("DARK_TRACK_KREL"))}
    # H5 (speed hole, 15 Nov): a SECOND, tight forward kernel added on top of the wide one (H1 replaced the wide one
    # and lost the pull out of rolling at full stick). Unset = no extra term.
    if _E("DARK_TRACK_K2") and "track_lin_vel_x" in r:
        t2 = copy.deepcopy(r["track_lin_vel_x"])
        t2.params = {**t2.params, "k": float(_E("DARK_TRACK_K2"))}
        t2.weight = float(_E("DARK_TRACK_W2", "1.0"))
        r["track_lin_vel_x_tight"] = t2
    # H7 (speed hole / cruise thrust, 15 Nov, file 12 L2): wheel-speed band above 3 m/s commands. Unset = no term.
    if _E("DARK_WHEEL_BAND"):
        from tpkg.mjlab.tasks.velocity.mdp.wheel_band import wheel_rim_band
        r["wheel_rim_band"] = R(func=wheel_rim_band, weight=-float(_E("DARK_WHEEL_BAND")),
                                params={"w_max": float(_E("DARK_WHEEL_BAND_W", "35.0")),
                                        "v_on": float(_E("DARK_WHEEL_BAND_V", "3.0"))})
    # H4 (strafe, 15 Nov): lateral kernel std = k|vy| clipped to [0.1, max]; T15 has k 0.4, max 0.25, so a robot that
    # does not strafe sits in the flat tail. std_min untouched: vy = 0 commands stay as tight (drift). Unset = unchanged.
    if _E("DARK_TRACK_Y_K") and "track_lin_vel_y" in r:
        r["track_lin_vel_y"].params = {**r["track_lin_vel_y"].params, "k": float(_E("DARK_TRACK_Y_K")),
                                       "std_max": float(_E("DARK_TRACK_Y_MAX", "0.5"))}
    if "directional_progress" in r:
        prog_max = x_max + float(_E("DARK_PROG_MARGIN")) if _E("DARK_PROG_MARGIN") else x_max
        r["directional_progress"].params = {**r["directional_progress"].params,
                                            "max_progress_rate": prog_max}
    # Terms that forbid the very thing we want. wheel_air_dwell pays for four
    # wheels down; joint_pos_penalty pulls legs back to the default pose.
    for name in ("wheel_air_dwell", "wheel_contact_cycles"):
        r.pop(name, None)
    for name, w in (("joint_pos_penalty", -0.03), ("lin_vel_z", -0.5), ("ang_vel_xy", -0.02),
                    ("flat_orientation", -1.5), ("base_height", -2.0), ("soft_landing", -5e-4),
                    ("ground_reaction_force_moving", -5e-6), ("action_rate", -0.02),
                    ("smoothness", -0.01)):
        if name in r:
            r[name].weight = w
    k = float(_E("DARK_GAIT_W", "1.0"))
    r["gait_stance_force"] = R(func=G.gait_stance_force, weight=1.0 * k, params={"sensor_name": WHEELS})
    r["gait_swing_force"] = R(func=G.gait_swing_force, weight=-2.0 * k, params={"sensor_name": WHEELS})
    r["gait_swing_clearance"] = R(func=G.gait_swing_clearance, weight=1.5 * k, params={})
    lock = float(_E("DARK_GAIT_LOCK", "0.0"))
    if lock > 0.0:                                   # off by default: earlier runs unchanged
        r["gait_phase_lock"] = R(func=G.gait_phase_lock, weight=lock, params={"sensor_name": WHEELS})
    r["wheel_rolling_slip"] = R(func=G.wheel_rolling_slip, weight=float(_E("DARK_SLIP_W", "-0.5")), params={"sensor_name": WHEELS})

    # ---- curriculum: tracked speed AND kept gait ----
    cfg.curriculum = {
        "terrain_levels": cfg.curriculum["terrain_levels"],
        "speed_levels": CurriculumTermCfg(
            func=G.speed_from_gait_tracking,
            params={"command_name": "twist", "x_start": x_start, "x_max": x_max,
                    "match_up": float(_E("DARK_MATCH_UP", "0.70"))}),
    }
    # Half the fleet unloaded while the gait forms; full payload band stays for the rest.
    cfg.events["base_inertia"].params = {**cfg.events["base_inertia"].params, "zero_frac": 0.5}
    return cfg
