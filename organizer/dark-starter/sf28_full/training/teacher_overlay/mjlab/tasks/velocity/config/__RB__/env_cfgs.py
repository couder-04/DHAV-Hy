import os
"""__PKGN__ the robot (wheeled) base velocity env builders (MJLab).

Scene / action / observation / event plumbing shared by the robot envs, built
to the deploy contract the exported controller configs assume
(``scripts/export_for___PKGL___controller.py``):

* **Actions** are eight per-leg terms, one position term + one velocity term
  per leg in leg order ``FL → FR → RL → RR``::

      [FL_h, FL_t, FL_c, FL_w,  FR_h, FR_t, FR_c, FR_w,
       RL_h, RL_t, RL_c, RL_w,  RR_h, RR_t, RR_c, RR_w]

  — the interleaved hip/thigh/calf/wheel hardware/SDK order (identity remap on
  deploy). mjlab's ActionManager concatenates term slices in registration order
  and resolves joint names in natural model order, which for this MJCF is
  exactly that interleaved order; the runner subclass asserts it at startup
  (``rl_cfg._assert___RB___deploy_contract``). Scales are the IsaacLab/deploy
  magnitudes (hip 0.125, thigh/calf 0.25, wheel per
  ``__RBU___WHEEL_ACTION_SCALE``), not the mjlab ``0.25·effort/kp`` convention.
* **Observations** keep the full 16-slot per-joint layout in all three joint
  blocks. ``joint_pos`` uses :func:`xo.joint_pos_rel_without_wheel` (wheel
  columns zeroed — a spinning wheel's absolute angle is meaningless; deploy
  feeds literal zeros via ``zero_dof_pos``). One-step actor obs:
  ``3 cmd + 3 ang_vel + 3 gravity + 16 joint_pos + 16 joint_vel + 16 actions
  = 57`` (60 once phase1 adds ``pose_commands``). ``joint_vel`` noise is
  uniform ±0.5; the wider ±1.5 band caused a zero-command wheel oscillation.
* **Sensor frames** for the wheel "feet" use the ``*_axle`` sites anchored in
  the CALF bodies at the wheel-axle position: same point as the wheel center,
  but non-spinning, so ``ray_alignment="yaw"`` stays well-defined (a site in
  the wheel body has ill-defined yaw as the wheel rotates). Clearance read
  from these frames carries a constant ``__RBU___WHEEL_RADIUS`` (0.086 m)
  offset above ground contact; clearance thresholds must add it.

Rewards are not configured here — the phase1 recipe replaces them wholesale.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    RayCastSensorCfg,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from __PKG__.mjlab.assets.__RB__ import (
    get___RB___robot_cfg,
    __RBU___ACTION_SCALE,
    __RBU___WHEEL_ACTION_SCALE,
    __RBU___WHEEL_VEL_LIMIT,
)
from __PKG__.mjlab.tasks.velocity.mdp import observations as xo

_WCLIP = float(os.environ.get("DARK_WHEEL_CLIP", __RBU___WHEEL_VEL_LIMIT))

# Leg joints (position-controlled) and wheels (velocity-controlled).
LEG_JOINT_NAMES = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
WHEEL_JOINT_NAMES = (".*_wheel_joint",)

LEG_ORDER = ("FL", "FR", "RL", "RR")

# Non-spinning wheel-axle sites (calf-anchored, at the wheel center) — the
# frames for all wheel-"foot" kinematics and terrain sensors.
AXLE_SITES = tuple(f"{leg}_axle" for leg in LEG_ORDER)

# Action term names, in deploy order. The Pos_*/Vel_* naming mirrors the
# IsaacLab the robot ActionsCfg so reward configs read the same on both backends.
POS_ACTION_TERMS = tuple(f"Pos_{leg}" for leg in LEG_ORDER)
VEL_ACTION_TERMS = tuple(f"Vel_{leg}" for leg in LEG_ORDER)

# --- Shared payload band --------------------------------------------------- #
# One source of truth for the phase recipes, which must agree: a band that
# widens across a warm-start boundary hands the next run a payload it has never
# seen. Defined here and applied per phase, leaving the legacy event below
# untouched for the non-phase __RB__ callers.
#
# alpha is a LOG-scale mass parameter: mass multiple = e^{2*alpha} against the
# 7.312 kg trunk.
#   lower  6.312/7.312 = 0.86324, ln/2 = -0.0735  ->  -1 kg
#   upper 17.312/7.312 = 2.36761, ln/2 = +0.4309  -> +10 kg
PAYLOAD_ALPHA_RANGE = (-0.0735, 0.4309)
# COM shift along body-frame +z (up), in metres. Asymmetric because the payload
# rides on top of the trunk: the -0.03 floor is fixed, only the ceiling moves.
PAYLOAD_T3_RANGE = (-0.03, 0.10)
# Fraction of envs pinned at nominal inertia (alpha=0, t=0) rather than drawn
# from the band, i.e. carrying no payload at all -- which a single uniform range
# cannot express, so without it no env ever sees the unloaded robot.
PAYLOAD_ZERO_FRAC = 0.2


def __RB___rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = make_velocity_env_cfg()

    # Contact budgets sized for the cylinder wheel primitives. Measured on rough
    # @4096 envs: ccd 500->50 is +6% steps/s, maxmatch 500->100 is +8%.
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.sim.mujoco.impratio = 10
    cfg.sim.mujoco.cone = "elliptic"
    cfg.sim.contact_sensor_maxmatch = 100

    cfg.scene.entities = {"robot": get___RB___robot_cfg(delayed=not play)}

    for sensor in cfg.scene.sensors or ():
        if sensor.name == "terrain_scan":
            assert isinstance(sensor, RayCastSensorCfg)
            assert isinstance(sensor.frame, ObjRef)
            sensor.frame.name = "base"

    # Wheels are the terrain-contact bodies (the robot "foot" analogue).
    wheel_geom_names = tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER)

    for sensor in cfg.scene.sensors or ():
        if sensor.name == "foot_height_scan":
            assert isinstance(sensor, TerrainHeightSensorCfg)
            sensor.frame = tuple(
                ObjRef(type="site", name=s, entity="robot") for s in AXLE_SITES
            )
            sensor.pattern = RingPatternCfg.single_ring(radius=0.04, num_samples=4)

    wheels_ground_cfg = ContactSensorCfg(
        name="wheels_ground_contact",
        primary=ContactMatch(mode="geom", pattern=wheel_geom_names, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
        # Force history feeds soft_landing (peak impact at first contact).
        # Histories are stored per PHYSICS SUBSTEP; must equal decimation (4)
        # or the first substep's impact peak is dropped.
        history_length=4,
    )
    # No self_collision / thigh_ground_touch / shank_ground_touch sensors:
    # nothing consumes them and together they cost ~16% rough step throughput.
    # An env that penalizes shank/thigh edge-leaning has to re-add them.
    trunk_ground_cfg = ContactSensorCfg(
        name="trunk_ground_touch",
        primary=ContactMatch(mode="geom", entity="robot", pattern=("trunk_collision",)),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="none",
        num_slots=1,
        history_length=4,
    )
    cfg.scene.sensors = (cfg.scene.sensors or ()) + (
        wheels_ground_cfg,
        trunk_ground_cfg,
    )

    if (
        cfg.scene.terrain is not None
        and cfg.scene.terrain.terrain_generator is not None
    ):
        cfg.scene.terrain.terrain_generator.curriculum = True

    # --- Actions: eight per-leg terms in deploy (interleaved) order ---
    cfg.actions = {}
    for leg in LEG_ORDER:
        cfg.actions[f"Pos_{leg}"] = JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(
                f"{leg}_hip_joint",
                f"{leg}_thigh_joint",
                f"{leg}_calf_joint",
            ),
            scale=__RBU___ACTION_SCALE,
            use_default_offset=True,
        )
        cfg.actions[f"Vel_{leg}"] = JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=(f"{leg}_wheel_joint",),
            scale=__RBU___WHEEL_ACTION_SCALE,
            use_default_offset=True,
            # Physical wheel-speed limit, enforced as a clamp on the velocity
            # TARGET (mjlab velocity actuators carry no ctrlrange). Emitted
            # into deploy.yaml per-joint clip, so sim2sim and the controller
            # clamp identically.
            # DARK_WHEEL_CLIP: a lower target cap keeps the wheel out of the suite's 80%-of-available band
            # (14*(1 - w/45) N.m leaves too little above ~38 rad/s); the motor curve itself is unchanged.
            clip={".*_wheel_joint": (-_WCLIP, _WCLIP)},
        )

    cfg.viewer.body_name = "base"
    cfg.viewer.distance = 2.0
    cfg.viewer.elevation = -10.0

    # --- HIM-compatible observation layout (deploy contract) ---
    # Actor: command(3) + base_ang_vel(3) + projected_gravity(3) +
    #        joint_pos_zeroed_wheels(16) + joint_vel(16) + actions(16) = 57
    # Critic: [actor_obs(57)] + base_lin_vel(3) + extras
    # All three joint blocks share the interleaved 16-slot per-joint order.
    _all_joints_cfg = SceneEntityCfg("robot")
    cfg.observations["actor"] = ObservationGroupCfg(
        terms={
            "command": ObservationTermCfg(
                func=mdp.generated_commands,
                params={"command_name": "twist"},
            ),
            "base_ang_vel": ObservationTermCfg(
                func=mdp.builtin_sensor,
                params={"sensor_name": "robot/imu_ang_vel"},
                scale=0.25,
                noise=Unoise(n_min=-0.2, n_max=0.2),
            ),
            "projected_gravity": ObservationTermCfg(
                func=mdp.projected_gravity,
                noise=Unoise(n_min=-0.05, n_max=0.05),
            ),
            "joint_pos": ObservationTermCfg(
                func=xo.joint_pos_rel_without_wheel,
                # biased: actor observes encoder-calibration-biased joint
                # positions (encoder_bias DR event); the critic keeps the true
                # values as privileged obs.
                params={"asset_cfg": _all_joints_cfg, "biased": True},
                noise=Unoise(n_min=-0.01, n_max=0.01),
            ),
            "joint_vel": ObservationTermCfg(
                func=mdp.joint_vel_rel,
                scale=0.05,
                noise=Unoise(n_min=-0.5, n_max=0.5),
            ),
            "actions": ObservationTermCfg(func=mdp.last_action),
        },
        concatenate_terms=True,
        enable_corruption=True,
        # The HIM estimator's temporal_steps derives from this
        # (him_model: history_size = obs_dim // num_one_step_obs), so adopting
        # an estimator trained at a different window length means changing it
        # here. Defaults to 6; only a bootstrap run sets the env var.
        history_length=int(os.environ.get("XT_ACTOR_HISTORY_LEN", 6)),
    )

    cfg.observations["critic"] = ObservationGroupCfg(
        terms={
            "command": ObservationTermCfg(
                func=mdp.generated_commands,
                params={"command_name": "twist"},
            ),
            "base_ang_vel": ObservationTermCfg(
                func=mdp.builtin_sensor,
                params={"sensor_name": "robot/imu_ang_vel"},
                scale=0.25,
            ),
            "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
            "joint_pos": ObservationTermCfg(
                func=xo.joint_pos_rel_without_wheel,
                params={"asset_cfg": _all_joints_cfg},
            ),
            "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel, scale=0.05),
            "actions": ObservationTermCfg(func=mdp.last_action),
            "base_lin_vel": ObservationTermCfg(
                func=mdp.builtin_sensor,
                params={"sensor_name": "robot/imu_lin_vel"},
            ),
            "height_scan": ObservationTermCfg(
                func=envs_mdp.height_scan,
                params={"sensor_name": "terrain_scan"},
            ),
            "foot_air_time": ObservationTermCfg(
                func=mdp.foot_air_time,
                params={"sensor_name": "wheels_ground_contact"},
            ),
            "foot_contact": ObservationTermCfg(
                func=mdp.foot_contact,
                params={"sensor_name": "wheels_ground_contact"},
            ),
            "foot_contact_forces": ObservationTermCfg(
                func=mdp.foot_contact_forces,
                params={"sensor_name": "wheels_ground_contact"},
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )

    # IsaacLab-parity obs bound of ±100 on every term: pathological states
    # (robots off the terrain grid with missed rays, solver escapes) must not
    # inject unbounded values into the rollout batch, where a single inf NaNs
    # the PPO update. Binds only in already-garbage regimes. Terms added later
    # by a phase recipe must re-apply it there.
    for group in ("actor", "critic"):
        for term in cfg.observations[group].terms.values():
            term.clip = (-100.0, 100.0)

    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-1.0, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-2.0, 2.0)
    twist_cmd.resampling_time_range = (10.0, 10.0)
    twist_cmd.rel_standing_envs = 0.1
    twist_cmd.rel_heading_envs = 0.5
    twist_cmd.heading_control_stiffness = 0.5

    cfg.events["foot_friction"].params["asset_cfg"].geom_names = wheel_geom_names
    cfg.events["foot_friction"].params["ranges"] = (0.04, 1.5)
    cfg.events["foot_friction"].params["operation"] = "abs"
    # Physics-consistent base mass/COM randomization on the 7.312 kg trunk:
    # alpha maps e^{2a} to a (-1, +3) kg band with inertia scaling consistently,
    # t carries the base_com bounds. This is the LEGACY band, kept for the
    # non-phase __RB__ callers; the phase recipes override it to the shared
    # PAYLOAD_* band above.
    cfg.events.pop("base_com", None)
    cfg.events["base_inertia"] = EventTermCfg(
        func=mdp.dr.pseudo_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
            "alpha_range": (-0.0735, 0.1719),
            "t1_range": (-0.025, 0.025),
            "t2_range": (-0.025, 0.025),
            "t3_range": (-0.03, 0.03),
        },
    )
    # Push disturbance override. `velocity_range` lives in params but
    # `interval_range_s` is a top-level field — setting it inside params is
    # silently ignored. Play mode pops push_robot, so this never fires there.
    push = cfg.events["push_robot"]
    push.interval_range_s = (1.0, 3.0)
    push.params["velocity_range"] = {
        "y": (-0.6, 0.6),
        "x": (-0.6, 0.6),
        "z": (-0.4, 0.4),
        "roll": (-0.52, 0.52),
        "pitch": (-0.52, 0.52),
        "yaw": (-1.0, 1.0),
    }

    # No ``pd_gains`` PD-gain DR: it randomizes gains across *all* actuator
    # groups and raises on the wheel's BuiltinVelocityActuator (mjlab pd_gains
    # supports position/PD actuators only). Re-add scoped to the two leg
    # actuator groups once mjlab exposes actuator-group scoping.

    # --- Rewards: none here — the phase recipe replaces the reward dict
    # wholesale. The base default terms reference legged-robot sensors that do
    # not exist in this scene.
    cfg.rewards = {}

    # Termination policy lives in the phase recipe (time_out + trunk
    # base_contact); the thigh illegal_contact went with its sensor.
    cfg.terminations.pop("fell_over", None)

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        cfg.terminations.pop("out_of_terrain_bounds", None)
        cfg.curriculum = {}
        cfg.events["randomize_terrain"] = EventTermCfg(
            func=envs_mdp.randomize_terrain,
            mode="reset",
            params={},
        )
        if cfg.scene.terrain is not None:
            if cfg.scene.terrain.terrain_generator is not None:
                cfg.scene.terrain.terrain_generator.curriculum = False
                cfg.scene.terrain.terrain_generator.num_cols = 5
                cfg.scene.terrain.terrain_generator.num_rows = 5
                cfg.scene.terrain.terrain_generator.border_width = 10.0

    return cfg


def __RB___flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = __RB___rough_env_cfg(play=play)

    cfg.sim.njmax = 300
    cfg.sim.mujoco.ccd_iterations = 50
    cfg.sim.contact_sensor_maxmatch = 64
    cfg.sim.nconmax = None

    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None

    remove_sensors = {
        "terrain_scan",
        "foot_height_scan",
        "trunk_ground_touch",
    }
    cfg.scene.sensors = tuple(
        s for s in (cfg.scene.sensors or ()) if s.name not in remove_sensors
    )
    cfg.observations["critic"].terms.pop("height_scan", None)

    cfg.terminations.pop("illegal_contact", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=mdp.bad_orientation,
        params={"limit_angle": math.radians(70.0)},
    )

    cfg.curriculum.pop("terrain_levels", None)

    return cfg
