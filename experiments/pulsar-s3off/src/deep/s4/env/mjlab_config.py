"""Build the mjlab configuration of the S4 robot environment (M1.4). Needs mjlab.

Physics, actuators, contact sensors, action terms and the two fall terminations. Rewards,
costs and observations are S4's own (`deep.s4.terms`, `deep.s4.observations`); they are read
from the simulator state each tick, so the mjlab reward and observation managers stay empty.
Self-collision stays ON (robot geoms contype 1 and conaffinity 1, as in the organisers' MJCF)
because the organisers count robot-on-robot contacts (D69, feedback of 30 Nov).
"""

import re
from functools import partial
from pathlib import Path

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as mjlab_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.spec_config import CollisionCfg
from mujoco import MjSpec, mjtGeom, mjtObj  # pyright: ignore[reportAttributeAccessIssue]

from deep.data.collection.actuators import LEG_PLATEAU_NM
from deep.leg_actuators import EVALUATOR_HIP_THIGH_DC, EVALUATOR_KNEE_DC
from deep.s2.targets import JOINT_NAMES, WHEEL_NAMES
from deep.s4.costs.config import FALL_TILT_RAD
from deep.s4.env.actuator_curves import (
    KNEE_SPEED_MULTIPLIER,
    KNEE_TORQUE_MULTIPLIER,
    WHEEL_NO_LOAD_SPEED_RAD_S,
    WHEEL_STALL_TORQUE_NM,
)
from deep.s4.env.config import (
    HIP_ACTION_SCALE_RAD,
    THIGH_CALF_ACTION_SCALE_RAD,
    WHEEL_ACTION_SCALE_RAD_S,
    S4EnvConfig,
)
from deep.s4.env.mjlab_actuator import (
    CappedWheelActuatorCfg,
    DynoLegActuatorCfg,
    EvaluatorDcLegActuatorCfg,
)

LONGEST_EPISODE_S = 240.0  # D101; shorter episodes end through the S4 world draw
LEG_BODY_PATTERN = tuple(
    f"{leg}_{part}_link" for leg in WHEEL_NAMES for part in ("hip", "thigh", "calf")
)


def actuator_cfgs(config: S4EnvConfig) -> tuple:
    """Return the hip / thigh, knee and wheel actuator configs with the official gains."""
    hip_thigh_names = (".*_hip_joint", ".*_thigh_joint")
    knee_names = (".*_calf_joint",)
    leg_stiffness = config.leg_stiffness_nm_rad
    leg_damping = config.leg_damping_nm_s_rad
    if config.leg_actuator_law == "evaluator_dc":
        legs = tuple(
            EvaluatorDcLegActuatorCfg(
                target_names_expr=names,
                effort_limit=stall_nm,
                saturation_effort=stall_nm,
                velocity_limit=no_load_rad_s,
                stiffness=leg_stiffness,
                damping=leg_damping,
            )
            for names, (stall_nm, no_load_rad_s) in (
                (hip_thigh_names, EVALUATOR_HIP_THIGH_DC),
                (knee_names, EVALUATOR_KNEE_DC),
            )
        )
    else:
        legs = (
            DynoLegActuatorCfg(
                target_names_expr=hip_thigh_names,
                effort_limit=LEG_PLATEAU_NM,
                curve_torque_multiplier=1.0,
                curve_speed_multiplier=1.0,
                stiffness=leg_stiffness,
                damping=leg_damping,
            ),
            DynoLegActuatorCfg(
                target_names_expr=knee_names,
                effort_limit=KNEE_TORQUE_MULTIPLIER * LEG_PLATEAU_NM,
                curve_torque_multiplier=KNEE_TORQUE_MULTIPLIER,
                curve_speed_multiplier=KNEE_SPEED_MULTIPLIER,
                stiffness=leg_stiffness,
                damping=leg_damping,
            ),
        )
    # D37 W-A: mjlab's DC-motor line is exactly 14 (1 - w/45), bounded by 14 N m.
    wheel_options = dict(
        target_names_expr=(".*_wheel_joint",),
        stiffness=0.0,
        damping=config.wheel_damping_nm_s_rad,
        effort_limit=WHEEL_STALL_TORQUE_NM,
        saturation_effort=WHEEL_STALL_TORQUE_NM,
        velocity_limit=WHEEL_NO_LOAD_SPEED_RAD_S,
    )
    cap = config.wheel_speed_cap
    if cap is None:
        wheel = DcMotorActuatorCfg(**wheel_options)
    else:
        wheel = CappedWheelActuatorCfg(
            **wheel_options, start_rad_s=cap.start_rad_s, cap_model=cap.model
        )
    return (*legs, wheel)


WHEEL_GEOM_PATTERN = re.compile(r"[FR][LR]_wheel_collision")
# Own collision bit: guards touch only each other, never the ground or the leg geoms.
WHEEL_GUARD_COLLISION_BIT = 4


def load_robot_spec(xml_path: Path, *, has_wheel_guards: bool = False) -> MjSpec:
    """Load the robot MJCF in place and drop its own motors; mjlab adds the S4 actuators.

    Sensors on those motors go too (they would name deleted actuators). With
    `has_wheel_guards`, every wheel gets a massless sphere (see `S4EnvConfig.has_wheel_guards`).
    """
    spec = MjSpec.from_file(str(xml_path))
    for sensor in list(spec.sensors):
        if sensor.objtype == mjtObj.mjOBJ_ACTUATOR:
            spec.delete(sensor)
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    if has_wheel_guards:
        _add_wheel_guards(spec)
    return spec


def _add_wheel_guards(spec: MjSpec) -> None:
    """Give each wheel body a wheel-radius sphere that collides only with the other guards."""
    wheels = [geom for geom in spec.geoms if WHEEL_GEOM_PATTERN.fullmatch(geom.name)]
    if len(wheels) != 4:
        raise ValueError(f"expected 4 wheel collision geoms, found {len(wheels)}")
    for wheel in wheels:
        guard = wheel.parent.add_geom()
        guard.name = wheel.name.replace("_collision", "_guard")
        guard.type = mjtGeom.mjGEOM_SPHERE
        guard.size = [wheel.size[0], 0.0, 0.0]
        guard.pos = wheel.pos
        guard.mass = 0.0
        guard.group = 3
        guard.contype = WHEEL_GUARD_COLLISION_BIT
        guard.conaffinity = WHEEL_GUARD_COLLISION_BIT


def robot_cfg(config: S4EnvConfig) -> EntityCfg:
    """Return the robot entity: MJCF from the configured path, self-collision kept on."""
    joint_positions = {
        f"{joint_name}_joint": position_rad
        for joint_name, position_rad in zip(
            JOINT_NAMES, config.default_joint_positions_rad, strict=True
        )
    }
    margin_m = config.self_clearance_margin_m
    collisions = CollisionCfg(
        geom_names_expr=(".*_collision.*",),
        contype=1,
        conaffinity=1,
        margin=margin_m,
        gap=margin_m,  # contacts within the margin are reported but exert no force
        disable_other_geoms=False,
    )
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(joint_pos=joint_positions),
        spec_fn=partial(
            load_robot_spec, config.robot_xml_path, has_wheel_guards=config.has_wheel_guards
        ),
        articulation=EntityArticulationInfoCfg(actuators=actuator_cfgs(config)),
        collisions=(collisions,),
    )


def contact_sensor_cfgs(config: S4EnvConfig | None = None) -> tuple[ContactSensorCfg, ...]:
    """Return wheel-ground, leg-ground (D69 bodies) and robot-on-robot contact sensors."""
    wheels = ContactSensorCfg(
        name="wheel_ground",
        primary=ContactMatch(mode="geom", pattern=r"[FR][LR]_wheel_collision", entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )
    legs = ContactSensorCfg(
        name="leg_ground",
        primary=ContactMatch(mode="body", pattern=LEG_BODY_PATTERN, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),  # force: the state builder thresholds the norm (1 N)
        reduce="maxforce" if config is not None and config.use_max_leg_ground_force else "none",
        num_slots=1,
    )
    self_contact = ContactSensorCfg(
        name="self_contact",
        primary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="base", entity="robot"),
        fields=("found", "force", "dist"),
        reduce="mindist",
        num_slots=1,
    )
    return wheels, legs, self_contact


def action_cfgs(config: S4EnvConfig | None = None) -> dict:
    """Return per-leg action terms in policy order: hip, thigh, calf targets, then the wheel."""
    actions = {}
    clip_rad_s = (
        config.wheel_target_clip_rad_s
        if config is not None and config.clip_wheel_targets and config.wheel_speed_cap is None
        else None
    )
    for leg in WHEEL_NAMES:
        actions[f"{leg}_legs"] = JointPositionActionCfg(
            entity_name="robot",
            actuator_names=(f"{leg}_hip_joint", f"{leg}_thigh_joint", f"{leg}_calf_joint"),
            scale={
                f"{leg}_hip_joint": HIP_ACTION_SCALE_RAD,
                f"{leg}_thigh_joint": THIGH_CALF_ACTION_SCALE_RAD,
                f"{leg}_calf_joint": THIGH_CALF_ACTION_SCALE_RAD,
            },
            use_default_offset=True,
            preserve_order=True,
        )
        actions[f"{leg}_wheel"] = JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=(f"{leg}_wheel_joint",),
            scale=WHEEL_ACTION_SCALE_RAD_S,
            use_default_offset=False,
            clip={f"{leg}_wheel_joint": (-clip_rad_s, clip_rad_s)} if clip_rad_s else None,
        )
    return actions


def env_cfg(config: S4EnvConfig, env_count: int) -> ManagerBasedRlEnvCfg:
    """Return the manager-based env config: flat plane, 2 kHz physics, 50 Hz policy."""
    terminations = {
        "time_out": TerminationTermCfg(func=mjlab_mdp.time_out, time_out=True),
        "tilted": TerminationTermCfg(
            func=mjlab_mdp.bad_orientation,
            params={"limit_angle": FALL_TILT_RAD},  # C1
        ),
        "low": TerminationTermCfg(
            func=mjlab_mdp.root_height_below_minimum,
            params={"minimum_height": config.fall_height_m},  # C1, on the flat plane
        ),
    }
    sim = SimulationCfg(
        nconmax=config.contacts_per_robot,
        njmax=config.constraints_per_robot,
        mujoco=MujocoCfg(
            timestep=config.physics_timestep_s,
            integrator=config.integrator,
            cone="elliptic",  # as the organisers' MJCF
            impratio=config.impratio,  # as the organisers' MJCF (attach drops it)
        ),
    )
    if config.contact_sensor_max_matches is not None:
        sim.contact_sensor_maxmatch = config.contact_sensor_max_matches
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            num_envs=env_count,
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={"robot": robot_cfg(config)},
            sensors=contact_sensor_cfgs(config),
        ),
        actions=action_cfgs(config),
        terminations=terminations,
        sim=sim,
        decimation=config.decimation,
        episode_length_s=LONGEST_EPISODE_S,
    )
