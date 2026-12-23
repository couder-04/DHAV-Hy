"""DRACO race env: phase1-highspeed + PS-aligned realism, staged S1/S2/S3.

Built ON TOP of ``dhav1w_phase1_highspeed_env_cfg`` so the 360-d actor obs,
16-d interleaved action and 414-d critic are untouched (the deploy contract
and the warm start from submission/final.pt both carry over).

What changes (all training-side):
  robot      condim-6 wheels with rolling resistance (matches the native eval
             XML), self-collision ON, actuator latency on ALL 16 joints.
  commands   RC driver model (race_mdp.RaceVelocityCommand) + piecewise-
             constant intent + rate-limited feasible reference for rewards.
  rewards    tracking re-pointed at race_ref / race_intent, + self-contact,
             joint-limit, positive mechanical power (COT), CaT probe.
  events     wheel mu 0.3-1.2 + torsional + rolling DR; payload up to +12 kg
             with COM +-11 cm xy / +22 cm z on the trunk (~+-7 / +14 cm robot
             COM at 10 kg); PS lateral impulse 150-350 N x 0.1 s; actuator wear
             and battery sag; encoder bias; joint friction/damping/armature.
  obs        IMU noise + per-episode bias; 0-1 step sensor delay (S2+);
             a privileged "aux" group for the training-only estimator head.
  terminate  65 deg tilt (hardware cutoff is 70 deg; leave a margin).
  terrain    flat / rough / perlin "grass" / waves / <=15 deg slopes / <=10 cm
             obstacles. No 2 m drop (not in the PS; it costs speed).
  curriculum forward cap gated on tracking error AND fall rate.
"""

from __future__ import annotations

import dataclasses
import math
import os
from dataclasses import dataclass

from mjlab.entity import EntityArticulationInfoCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.terrains import (
    BoxFlatTerrainCfg,
    HfDiscreteObstaclesTerrainCfg,
    HfPerlinNoiseTerrainCfg,
    HfPyramidSlopedTerrainCfg,
    HfRandomUniformTerrainCfg,
    HfWaveTerrainCfg,
    TerrainGeneratorCfg,
)
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.utils.noise.noise_cfg import NoiseModelWithAdditiveBiasCfg
from mjlab.utils.spec_config import CollisionCfg

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as K
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase1_highspeed_env_cfg import (
    dhav1w_phase1_highspeed_env_cfg,
)

from . import race_mdp as rm

LEG_ORDER = ("FL", "FR", "RL", "RR")
AXLE_SITES = tuple(f"{leg}_axle" for leg in LEG_ORDER)
WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER)
LEG_JOINTS = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")


@dataclass(frozen=True)
class RaceStage:
    name: str
    cap_start: float
    cap_max: float
    act_delay: tuple[int, int]      # physics steps (5 ms each in training)
    obs_delay: int                  # policy steps (20 ms each)
    impulse: tuple[float, float]    # N
    push_interval: tuple[float, float]


STAGES = {
    # S1: re-learn the warm-started gait under eval-like contact + yaw lanes.
    "s1": RaceStage("s1", 1.0, 2.5, (1, 4), 0, (100.0, 250.0), (4.0, 8.0)),
    # S2: speed. Gate opens to 3.4 m/s, 40 ms worst actuator latency.
    "s2": RaceStage("s2", 2.5, 3.4, (1, 8), 1, (150.0, 350.0), (3.0, 7.0)),
    # S3: race polish. 60 ms worst latency, full disturbance set.
    "s3": RaceStage("s3", 3.2, 3.4, (2, 12), 1, (150.0, 350.0), (3.0, 6.0)),
}

# Matches the evaluator XML contact model: condim 6, mu 0.8, torsion 0.02,
# rolling 0.01 m (~0.56 N.m drag per loaded wheel). Self-collision ON.
RACE_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={r"^[FR][LR]_wheel_collision$": 6, ".*_collision": 1},
    priority={r"^[FR][LR]_wheel_collision$": 1},
    friction={r"^[FR][LR]_wheel_collision$": (0.8, 0.02, 0.01)},
    solimp={r"^[FR][LR]_wheel_collision$": (0.9, 0.95, 0.023)},
    contype=1,
    conaffinity=1,
)


def _race_articulation(delay: tuple[int, int], hold_prob: float = 0.0) -> EntityArticulationInfoCfg:
    """Same latency model on every actuator group (one fused delay buffer).
    hold_prob=1.0 freezes the buffer's own sampling (v2 sets lags per env)."""
    lo, hi = delay
    acts = tuple(
        dataclasses.replace(
            a,
            delay_min_lag=lo,
            delay_max_lag=hi,
            delay_hold_prob=hold_prob,
            delay_update_period=0,
        )
        for a in (K.DHAV1W_HIP_ACTUATOR_CFG, K.DHAV1W_KNEE_ACTUATOR_CFG,
                  K.DHAV1W_WHEEL_ACTUATOR_CFG)
    )
    return EntityArticulationInfoCfg(actuators=acts, soft_joint_pos_limit_factor=0.9)


def _race_terrain(play: bool) -> TerrainGeneratorCfg:
    tan15 = math.tan(math.radians(15.0))
    gen = TerrainGeneratorCfg(
        seed=7,
        size=(24.0, 24.0),
        border_width=50.0,
        num_rows=10,
        num_cols=10,
        curriculum=True,
        difficulty_range=(0.0, 1.0),
        sub_terrains={
            "flat": BoxFlatTerrainCfg(proportion=0.25),
            "rough": HfRandomUniformTerrainCfg(
                proportion=0.20, noise_range=(0.005, 0.07), noise_step=0.005,
                downsampled_scale=0.2, horizontal_scale=0.2, scale_with_difficulty=True,
            ),
            "grass": HfPerlinNoiseTerrainCfg(
                proportion=0.15, height_range=(0.0, 0.06), octaves=4, scale=4.0,
                horizontal_scale=0.2, resolution=0.2,
            ),
            "waves": HfWaveTerrainCfg(
                proportion=0.10, amplitude_range=(0.0, 0.08), num_waves=4,
                horizontal_scale=0.2,
            ),
            "slope": HfPyramidSlopedTerrainCfg(
                proportion=0.08, slope_range=(0.0, tan15), platform_width=3.0,
                horizontal_scale=0.2,
            ),
            "slope_inv": HfPyramidSlopedTerrainCfg(
                proportion=0.07, slope_range=(0.0, tan15), platform_width=3.0,
                inverted=True, horizontal_scale=0.2,
            ),
            "obstacles": HfDiscreteObstaclesTerrainCfg(
                proportion=0.15, obstacle_width_range=(0.3, 1.0),
                obstacle_height_range=(0.02, 0.10), num_obstacles=40,
                platform_width=2.0, horizontal_scale=0.2,
            ),
        },
    )
    if play:
        gen.num_rows = 5
        gen.num_cols = 5
        gen.border_width = 10.0
    return gen


def _race_terrain_v2(play: bool) -> TerrainGeneratorCfg:
    """v2: everything at speed. Adds curb rings the robot cannot drive around
    (race_terrain.py) and raises obstacles to 12 cm, above the 10 cm test curb."""
    from .race_terrain import RaceCurbRingsTerrainCfg

    gen = _race_terrain(play)
    st = gen.sub_terrains
    share = {"flat": 0.15, "rough": 0.15, "grass": 0.15, "waves": 0.08,
             "slope": 0.07, "slope_inv": 0.05, "obstacles": 0.15}
    for k, p in share.items():
        st[k].proportion = p
    st["obstacles"].obstacle_height_range = (0.02, 0.12)
    st["curb_rings"] = RaceCurbRingsTerrainCfg(proportion=0.20, height_range=(0.03, 0.12))
    return gen


def _retarget(rew: dict, names, command_name: str) -> None:
    for n in names:
        t = rew.get(n)
        if t is not None and "command_name" in t.params:
            t.params = {**t.params, "command_name": command_name}


def _apply_overdrive(rew: dict) -> None:
    """Above ~3.3 m/s of stick the wheels are out of torque, so any extra speed
    must come from the legs striding while the wheels roll. Only for those
    commands: relax the terms that forbid lifting a wheel or moving the legs,
    lift the progress cap, and pay for real excess speed. Safety terms are
    untouched: tilt/orientation, self-contact, joint limits, soft landing, the
    65 deg termination and every CaT constraint."""
    relax = {"wheel_air_dwell": 0.1, "wheel_contact_cycles": 0.1, "joint_pos_penalty": 0.2,
             "base_height": 0.3, "lin_vel_z": 0.3, "action_rate": 0.5, "smoothness": 0.5}
    for name, s in relax.items():
        if name in rew:
            rew[name].func = rm.speed_gated(rew[name].func, lo=3.2, hi=3.5, scale_hi=s)
    if "directional_progress" in rew:
        rew["directional_progress"].params = {
            **rew["directional_progress"].params, "max_progress_rate": 4.5}
    rew["overspeed_bonus"] = RewardTermCfg(func=rm.overspeed_bonus, weight=2.0, params={})


def _ablations() -> set[str]:
    """RACE_ABLATE="latency,ref,lanes,dr" switches parts off (tech-report ablations)."""
    return {s.strip() for s in os.environ.get("RACE_ABLATE", "").split(",") if s.strip()}


def dhav1w_race_env_cfg(stage: str = "s2", play: bool = False) -> ManagerBasedRlEnvCfg:
    st = STAGES[stage]
    ablate = _ablations()
    if "latency" in ablate:
        st = dataclasses.replace(st, act_delay=(0, 0), obs_delay=0)
    cfg = dhav1w_phase1_highspeed_env_cfg(play=play)

    # ------------------------------------------------------------ robot
    robot = cfg.scene.entities["robot"]
    robot.collisions = (RACE_COLLISION,)
    if not play:
        robot.articulation = _race_articulation(st.act_delay)
    cfg.sim.nconmax = None  # self-collision adds contacts; let mjlab size it
    cfg.sim.njmax = max(int(getattr(cfg.sim, "njmax", 300) or 300), 600)

    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        ContactSensorCfg(
            name="self_collision",
            primary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
            fields=("found", "force"),
            reduce="none",
            num_slots=1,
            history_length=4,
        ),
    )

    # ---------------------------------------------------------- commands
    twist = rm.upgrade_to_race_command(cfg)
    if not play:
        twist.resampling_time_range = (4.0, 8.0)
        twist.ranges.lin_vel_x = (-1.0, st.cap_start)
        twist.ranges.lin_vel_y = (-1.0, 1.0)
        twist.ranges.ang_vel_z = (-1.5, 1.5)
        twist.rel_standing_envs = 0.10
    if play or "lanes" in ablate:
        for k in ("p_launch", "p_dv", "p_yaw_speed", "p_omni", "p_brake"):
            setattr(twist, k, 0.0)
        twist.jitter_std = (0.0, 0.0, 0.0)
    cfg.commands["race_intent"] = rm.RaceIntentCommandCfg()
    ref_cfg = rm.RaceRefCommandCfg()
    # RACE_REF_ACC: forward launch acceleration of the reference (m/s^2). This is the
    # real "delta-v" knob. Front wheels unload at a ~ g*0.22/h_com: ~5.4 m/s^2 bare
    # (22.9 kg, COM ~0.40 m), ~4.3 with 10 kg at +14 cm and COM 7 cm aft; mu 0.45
    # caps it at ~4.4. 3.5 -> 4.5 saves only ~0.1 s over 100 m. Sweep 3.0/3.5/4.5.
    if os.environ.get("RACE_REF_ACC"):
        a = float(os.environ["RACE_REF_ACC"])
        ref_cfg.acc = (a, ref_cfg.acc[1], ref_cfg.acc[2])
    cfg.commands["race_ref"] = ref_cfg

    # ----------------------------------------------------------- rewards
    rew = cfg.rewards
    _retarget(rew, ("track_lin_vel_x", "track_lin_vel_x_lin", "track_lin_vel_y_lin",
                    "track_lin_vel_y", "track_ang_vel_z", "no_command_motion"),
              "race_intent" if "ref" in ablate else "race_ref")
    _retarget(rew, ("track_avg_lin_vel_xy", "directional_progress", "off_direction",
                    "wheel_air_dwell", "soft_landing", "joint_pos_penalty", "stand_still",
                    "ground_reaction_force_moving"), "race_intent")
    for name, std_max in (("track_lin_vel_x", 0.8), ("track_avg_lin_vel_xy", 0.6)):
        if name in rew:
            rew[name].params = {**rew[name].params, "std_max": std_max}
    if "directional_progress" in rew:
        rew["directional_progress"].params = {
            **rew["directional_progress"].params, "max_progress_rate": 3.5}
    legs = SceneEntityCfg("robot", joint_names=LEG_JOINTS)
    rew["self_contact"] = RewardTermCfg(
        func=rm.self_contact_penalty, weight=-1.0,
        params={"sensor_name": "self_collision", "force_threshold": 5.0})
    rew["joint_limits"] = RewardTermCfg(
        func=envs_mdp.joint_pos_limits, weight=-2.0, params={"asset_cfg": legs})
    rew["mech_power"] = RewardTermCfg(
        func=rm.positive_mech_power, weight=-3.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot")})
    rew["cat_probe"] = RewardTermCfg(
        func=rm.CatProbe, weight=1.0e-6,
        params={"leg_cfg": legs, "self_collision_sensor": "self_collision",
                "tilt0": 0.60, "rate0": 4.0})

    # --------------------------------------------- overdrive (opt-in, pilot)
    # RACE_OVERDRIVE=1: above ~3.3 m/s of stick the wheels are out of torque, so
    # any extra speed must come from the legs striding while the wheels roll.
    # Only for those commands: relax the terms that forbid lifting a wheel or
    # moving the legs, lift the progress cap, and pay for real excess speed.
    # Safety terms are untouched: tilt/orientation, self-contact, joint limits,
    # soft landing, the 65 deg termination and every CaT constraint.
    if os.environ.get("RACE_OVERDRIVE") == "1":
        _apply_overdrive(rew)

    # ------------------------------------------------------ terminations
    cfg.terminations["tilt_65"] = TerminationTermCfg(
        func=rm.tilt_exceeds, params={"limit_deg": 65.0})

    # ------------------------------------------------------- observations
    actor = cfg.observations["actor"].terms
    actor["base_ang_vel"].noise = NoiseModelWithAdditiveBiasCfg(
        noise_cfg=UniformNoiseCfg(n_min=-0.2, n_max=0.2),
        bias_noise_cfg=UniformNoiseCfg(n_min=-0.06, n_max=0.06))
    actor["projected_gravity"].noise = NoiseModelWithAdditiveBiasCfg(
        noise_cfg=UniformNoiseCfg(n_min=-0.05, n_max=0.05),
        bias_noise_cfg=UniformNoiseCfg(n_min=-0.03, n_max=0.03))
    if st.obs_delay > 0 and not play:
        for n in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
            actor[n].delay_min_lag = 0
            actor[n].delay_max_lag = st.obs_delay
    cfg.observations["aux"] = ObservationGroupCfg(
        terms={
            "lin_vel": ObservationTermCfg(func=rm.aux_lin_vel),
            "wheel_friction": ObservationTermCfg(
                func=rm.aux_wheel_friction,
                params={"asset_cfg": SceneEntityCfg("robot", geom_names=WHEEL_GEOMS)}),
            "payload": ObservationTermCfg(
                func=rm.aux_payload,
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("base",))}),
            "wear": ObservationTermCfg(func=rm.aux_wear),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )

    # ------------------------------------------------------------ terrain
    cfg.scene.terrain.terrain_type = "generator"
    cfg.scene.terrain.terrain_generator = _race_terrain(play)
    cfg.scene.terrain.max_init_terrain_level = 4 if play else 0

    if play:
        return cfg

    # ------------------------------------------------------------- events
    ev = cfg.events
    if "dr" in ablate:  # keep only the repo's own DR (no race realism events)
        cfg.curriculum.pop("speed_levels", None)
        cfg.curriculum["race_gate"] = CurriculumTermCfg(
            func=rm.race_speed_gate,
            params={"command_name": "twist", "ref_name": "race_ref",
                    "x_start": st.cap_start, "x_max": st.cap_max})
        return cfg
    if "foot_friction" in ev:
        ev["foot_friction"] = dataclasses.replace(
            ev["foot_friction"],
            mode="reset",
            params={
                **ev["foot_friction"].params,
                "ranges": {0: (0.3, 1.2), 1: (0.005, 0.03), 2: (0.0, 0.025)},  # rolling up to turf drag
                "axes": [0, 1, 2],
                "operation": "abs",
            },
        )
    if "base_inertia" in ev:
        ev["base_inertia"].params = {
            **ev["base_inertia"].params,
            "alpha_range": (-0.0735, 0.46),   # trunk 6.8 -> 20.3 kg (+12 kg)
            "t1_range": (-0.11, 0.11),
            "t2_range": (-0.11, 0.11),
            "t3_range": (-0.03, 0.22),
        }
    if "push_robot" in ev:
        ev["push_robot"].interval_range_s = st.push_interval
    ev["lateral_impulse"] = EventTermCfg(
        func=rm.LateralImpulse, mode="step",
        params={"force_range": st.impulse, "duration_s": (0.08, 0.12),
                "cooldown_s": (3.0, 8.0),
                "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                "yaw_torque": 10.0, "body_point_offset": (0.0, 0.0, 0.10)})
    ev["actuator_wear"] = EventTermCfg(func=rm.actuator_wear, mode="reset", params={})
    ev["encoder_bias_race"] = EventTermCfg(
        func=envs_mdp.dr.encoder_bias, mode="reset",
        params={"bias_range": (-0.02, 0.02), "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)})
    all_j = SceneEntityCfg("robot", joint_names=(".*_joint",))
    ev["joint_friction"] = EventTermCfg(
        func=envs_mdp.dr.joint_friction, mode="startup",
        params={"ranges": (0.5, 1.5), "operation": "scale", "asset_cfg": all_j})
    ev["joint_damping"] = EventTermCfg(
        func=envs_mdp.dr.joint_damping, mode="startup",
        params={"ranges": (0.7, 1.3), "operation": "scale", "asset_cfg": all_j})
    ev["joint_armature"] = EventTermCfg(
        func=envs_mdp.dr.joint_armature, mode="startup",
        params={"ranges": (0.8, 1.2), "operation": "scale", "asset_cfg": all_j})

    # --------------------------------------------------------- curriculum
    cfg.curriculum.pop("speed_levels", None)
    cfg.curriculum["race_gate"] = CurriculumTermCfg(
        func=rm.race_speed_gate,
        params={"command_name": "twist", "ref_name": "race_ref",
                "x_start": st.cap_start, "x_max": st.cap_max, "step": 0.1,
                "min_episodes": 1500},
    )
    return cfg


# ----------------------------------------------------------------------------
# DRACO v2: same robot, rewards and observations as S2; difficulty is grown by
# race_v2.race_v2_curriculum one axis at a time instead of switched on at once.
# ----------------------------------------------------------------------------
V2_MAX_LAG = 8  # physics steps of 5 ms -> up to 40 ms actuator latency at level 1


def dhav1w_race_v2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    from . import race_v2 as v2

    cfg = dhav1w_race_env_cfg("s2", play=play)
    if play:
        return cfg
    s0 = float(os.environ.get("RACE_V2_SPEED0", 0.6))

    # Latency: buffer spans 0..V2_MAX_LAG but never re-samples on its own;
    # LevelLatency sets each env's lag from its "act" level every step.
    cfg.scene.entities["robot"].articulation = _race_articulation((0, V2_MAX_LAG), hold_prob=1.0)

    # Commands: adaptive command scheduling first (BP2, arXiv 2609.13289): the
    # next target is drawn near the CURRENT speed (DV lane) most of the time.
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-min(1.0, s0), s0 + 0.2)
    twist.p_launch, twist.p_dv, twist.p_yaw_speed = 0.12, 0.40, 0.10
    twist.p_omni, twist.p_brake = 0.15, 0.05

    # Terrain: curb rings that cannot be steered around + 12 cm obstacles, so
    # obstacles are met at full speed by design, not by chance.
    cfg.scene.terrain.terrain_generator = _race_terrain_v2(play)

    ev = cfg.events
    # push axis: the PS impulse and the repo's velocity kicks scale with level;
    # above 1.5 m/s, 40% of impulses are SNAGS (a front wheel catching an
    # unseen curb: backward jolt low at a front corner -> pitch + yaw).
    if "lateral_impulse" in ev:
        ev["lateral_impulse"].params = {**ev["lateral_impulse"].params, "level_axis": "push",
                                        "snag_prob": 0.4}
    if "push_robot" in ev:
        p = ev["push_robot"]
        p.func = v2.leveled(p.func, "push", easy={"velocity_range": {}})
    # mass axis: payload mass + COM shift grow from the bare trunk.
    if "base_inertia" in ev:
        b = ev["base_inertia"]
        b.func = v2.leveled(b.func, "mass", easy={
            "alpha_range": (0.0, 0.0), "t1_range": (0.0, 0.0),
            "t2_range": (0.0, 0.0), "t3_range": (0.0, 0.0)})
    # ground axis: wheel friction narrows to ~turf-good at level 0.
    if "foot_friction" in ev:
        f = ev["foot_friction"]
        f.func = v2.leveled(f.func, "ground", easy={
            "ranges": {0: (0.8, 1.0), 1: (0.015, 0.02), 2: (0.005, 0.01)}})
    # act axis: latency + wear/battery sag.
    ev["actuator_wear"].params = {**ev["actuator_wear"].params, "level_axis": "act"}
    ev["race_latency"] = EventTermCfg(
        func=v2.LevelLatency, mode="step",
        params={"min_lag": 1, "max_lag": V2_MAX_LAG, "jitter": 1})

    cfg.curriculum["race_gate"] = CurriculumTermCfg(
        func=v2.race_v2_curriculum,
        params={"command_name": "twist", "ref_name": "race_ref"})
    return cfg


# ----------------------------------------------------------------------------
# DRACO race R: the one-notebook pipeline (Part A safe <= 3.4 m/s, Part B skate
# past the 3.44 m/s wheel limit). S2 robot/obs/DR (the pilot's own env, so the
# actor warm start is exact), full speed range from step 0 (no speed gate to
# dead-lock), v2 terrain (curb rings + 12 cm obstacles, per-robot terrain
# levels), a linear yaw-tracking term so steering has a gradient, and snag
# disturbances that grow only while the fleet is not falling.
# ----------------------------------------------------------------------------
R_CAP = {"a": 3.4, "b": 4.2}


def dhav1w_race_r_env_cfg(part: str = "a", play: bool = False, focus: bool = False) -> ManagerBasedRlEnvCfg:
    """focus=True (Race-Dhav1w-RF): Part A aimed at the pilot's measured failures — falls on
    10 cm curbs with 10 kg at every speed (tips at launch with a high payload), and no steering."""
    part = part.lower()
    cfg = dhav1w_race_env_cfg("s2", play=play)
    rew = cfg.rewards
    yaw_lin = RewardTermCfg(func=rm.track_ang_vel_z_lin, weight=1.0 if focus else 0.6,
                            params={"command_name": "race_ref", "scale": 1.0})
    if part == "b":
        _apply_overdrive(rew)
        # Steering at overdrive still matters (the driver steers), but the gait
        # needs room: half weight above 3.6 m/s of stick.
        yaw_lin.func = rm.speed_gated(yaw_lin.func, lo=3.4, hi=3.6, scale_hi=0.5)
        rew["skate_sweep"] = RewardTermCfg(
            func=rm.SkateSweep, weight=0.5,
            params={"sensor_name": "wheels_ground_contact", "lo": 3.3, "hi": 3.6, "max_v": 1.0})
    rew["track_ang_vel_z_lin"] = yaw_lin
    if play:
        return cfg

    cap = R_CAP[part]
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-1.0, cap)
    twist.p_launch, twist.p_dv, twist.p_yaw_speed = 0.20, 0.25, 0.20
    twist.p_omni, twist.p_brake = 0.15, 0.05
    if part == "b":
        # most launches above the wheel limit; DV lane keeps targets near the
        # current speed (adaptive command scheduling, arXiv 2609.13289)
        twist.launch_frac = (0.7, 1.0)

    cfg.scene.terrain.terrain_generator = _race_terrain_v2(play)
    cfg.scene.terrain.max_init_terrain_level = 2

    ev = cfg.events
    if "lateral_impulse" in ev:
        ev["lateral_impulse"].params = {**ev["lateral_impulse"].params, "snag_prob": 0.4,
                                        "snag_scale_attr": "_race_snag_g"}
    if focus:
        st = cfg.scene.terrain.terrain_generator.sub_terrains
        share = {"flat": 0.10, "rough": 0.10, "grass": 0.12, "waves": 0.06, "slope": 0.07,
                 "slope_inv": 0.05, "obstacles": 0.20, "curb_rings": 0.30}
        for k, p in share.items():
            st[k].proportion = p
        if "base_inertia" in ev:
            # trunk 8.1 -> 21.1 kg (mass x e^{2 alpha}); payload COM biased high (+5..+22 cm)
            ev["base_inertia"].params = {**ev["base_inertia"].params,
                                         "alpha_range": (0.0, 0.48), "t3_range": (0.05, 0.22)}

    cfg.curriculum["race_gate"] = CurriculumTermCfg(
        func=rm.race_robust_curriculum,
        params={"command_name": "twist", "ref_name": "race_ref", "cap": cap})
    return cfg


# ----------------------------------------------------------------------------
# DRACO race C (Race-Dhav1w-RC): curb stepping. Warm-started from race-long Part A,
# which already steers and handles slippery ground; the one test it failed is the
# 10 cm curb with 10 kg (falls on that curb at every stick, and overspeeds with payload).
# ----------------------------------------------------------------------------
def dhav1w_race_c_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    from mjlab.envs.mdp.terminations import nan_detection

    cfg = dhav1w_race_r_env_cfg("a", play=play)
    rew = cfg.rewards
    rew["curb_reflex"] = RewardTermCfg(
        func=rm.CurbReflex, weight=1.5,
        params={"sensor_name": "wheels_ground_contact", "f_min": 40.0, "ratio": 0.8,
                "n_confirm": 2, "hold_s": 0.4, "lift_full": 0.10})
    rew["wheel_edge_hit"] = RewardTermCfg(
        func=rm.wheel_edge_hit, weight=-0.3,
        params={"sensor_name": "wheels_ground_contact", "f_min": 40.0, "ratio": 0.8})
    rew["overspeed"] = RewardTermCfg(
        func=rm.overspeed, weight=-2.0, params={"command_name": "race_ref", "margin": 0.15})
    # a physics blow-up resets that one robot instead of crashing the whole run
    # (both previous runs lost ~40 % of their training to "NaN observation" crashes)
    cfg.terminations["nan_state"] = TerminationTermCfg(func=nan_detection, time_out=False)
    if play:
        return cfg

    st = cfg.scene.terrain.terrain_generator.sub_terrains
    share = {"flat": 0.10, "rough": 0.08, "grass": 0.10, "waves": 0.05, "slope": 0.09,
             "slope_inv": 0.05, "obstacles": 0.18, "curb_rings": 0.35}
    for k, p in share.items():
        st[k].proportion = p
    ev = cfg.events
    # disturbances at the problem statement's values (training falls were 30-80 %, too
    # hard to learn from): payload 0..+10 kg on the trunk (8.08 kg x e^{2a}, a <= 0.41),
    # COM height up to +16 cm, side impulses 100..250 N
    if "base_inertia" in ev:
        ev["base_inertia"].params = {**ev["base_inertia"].params,
                                     "alpha_range": (0.0, 0.41), "t3_range": (0.0, 0.16)}
    if "lateral_impulse" in ev:
        ev["lateral_impulse"].params = {**ev["lateral_impulse"].params, "force_range": (100.0, 250.0)}
    return cfg


# ----------------------------------------------------------------------------
# DRACO-RMA Master Environment (Race-Dhav1w-Master):
# Jack of all trades, master of all. Integrates skating (RMA CPG & stability),
# 10 cm curbs traversal, slippery ice traction, dynamic roll-banking, and +10 kg payload.
# ----------------------------------------------------------------------------
def dhav1w_race_master_env_cfg(play: bool = False, use_cpg: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_race_c_env_cfg(play=play)
    rew = cfg.rewards

    # High-speed lateral stability & yaw drift penalties
    rew["lateral_velocity"] = RewardTermCfg(
        func=rm.lateral_velocity_penalty,
        weight=-2.0,
        params={"command_name": "twist", "v_start": 2.5, "v_end": 3.5},
    )
    rew["heading_drift"] = RewardTermCfg(
        func=rm.heading_drift_penalty,
        weight=-1.5,
        params={"command_name": "twist", "v_start": 2.5, "v_end": 3.5},
    )
    # Controlled wheel-slip & CoM support-margin penalties
    rew["slip_excess"] = RewardTermCfg(
        func=rm.slip_excess,
        weight=-0.15,
        params={
            "sensor_name": "wheels_ground_contact",
            "command_name": "twist",
            "v_start": 3.0,
            "v_end": 3.6,
            "deadband": 0.35,
        },
    )
    rew["high_speed_com"] = RewardTermCfg(
        func=rm.high_speed_com,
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
    # Diagonal phase contact coordination
    rew["phase_contact"] = RewardTermCfg(
        func=rm.phase_contact,
        weight=0.15,
        params={
            "sensor_name": "wheels_ground_contact",
            "command_name": "twist",
            "v_start": 3.0,
            "v_end": 3.6,
            "duty": 0.50,
        },
    )
    # Dynamic motorcycle roll-banking
    rew["dynamic_roll_banking"] = RewardTermCfg(
        func=rm.dynamic_roll_banking,
        weight=2.0,
        params={"command_name": "twist", "v_min": 1.5, "wz_min": 0.15},
    )

    # Extended speed envelope up to 5.0 m/s
    cmd = cfg.commands.get("twist")
    if cmd is not None and hasattr(cmd, "ranges"):
        cmd.ranges.lin_vel_x = (-1.0, 5.0)

    # Optional CPG action prior
    if use_cpg:
        from .race_actions import CPGPositionActionCfg, _DIAGONAL_PHASES
        for leg in ("FL", "FR", "RL", "RR"):
            name = f"Pos_{leg}"
            if name in cfg.actions:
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
                    phase_offset=_DIAGONAL_PHASES[leg],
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

    if play:
        return cfg

    # Balanced all-terrain mix: flat dash, rough, slippery ice, obstacles & curbs
    st = cfg.scene.terrain.terrain_generator.sub_terrains
    master_share = {
        "flat": 0.20,       # top-speed sprint & launch
        "rough": 0.10,      # continuous bumps
        "grass": 0.15,      # low-friction / compliance
        "waves": 0.05,      # undulating surface
        "slope": 0.10,      # slope climbs
        "slope_inv": 0.05,  # downhill braking
        "obstacles": 0.15,  # discrete step bumps
        "curb_rings": 0.20, # 10 cm curbs
    }
    for k, p in master_share.items():
        if k in st:
            st[k].proportion = p

    return cfg
