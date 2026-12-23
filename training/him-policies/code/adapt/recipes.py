"""Environment recipes: how an arm's training world differs from the base task.

Methods (methods.py) change the learner; recipes change the world it trains in,
so the two compose into one task id: ``<base>-<Recipe>-<Method>``.

``stock``   the base task unchanged.
``target``  the target operating envelope:

  speed    forward-speed curriculum ceiling raised to ``vx_max``. The tracking
           kernels' std_max and the progress cap scale with it: a fixed kernel
           saturates at high commands (a 1 m/s error at std 0.25 pays
           exp(-16)), its gradient vanishes, and standing still wins.
  turning  lateral command +-``vy_max`` (default 1.5 m/s) and yaw rate
           +-2.0 rad/s (the base trains +-1.0 / +-1.0 but its own evaluator
           commands +-1.5 / +-2.0), with the y / yaw kernels widened by the
           same rule.
  push     lateral push up to 1.2 m/s. 250 N for 0.1 s is an impulse of
           25 N*s: 1.09 m/s on the 22.9 kg robot, 0.75 m/s with +10 kg.
  payload  trunk mass -1 .. +12 kg; COM +-7 cm in x/y and -3 .. +14 cm in z.
  tilt     the episode ends past 70 deg roll or pitch (the hardware cut-off).
  terrain  the 0.2 .. 2 m cliff column becomes a field of discrete bumps and
           pits whose height ramps 2 -> 10 cm with difficulty (obstacles of
           ~10 cm are the stated requirement; the cliff is not).
  self     leg-vs-leg and leg-vs-trunk collisions are simulated (explicit
           contact pairs; the base model lets the robot pass through itself)
           and penalized per step in contact.
  power    mechanical power sum |tau * qdot| over all 16 joints is penalized,
           so cost of transport is part of the objective (the base penalizes
           only leg torque^2 and never the wheels).
  limits   leg joints beyond 90% of their range are penalized (the base reward
           set drops mjlab's joint-limit term).
  nan_reset  an env whose physics state turns non-finite is terminated and
           reset (mjlab ``nan_detection``) instead of stopping the whole run
           when rsl_rl meets the NaN in the next observation.

Wheel friction (0.04 .. 1.5) and actuator delay (``--max_delay``) are already
randomized by the base task and are left alone.

``target_s2r``  ``target`` plus the sim-to-real gaps the base task does not
model, each a separately switchable part (``skip=`` / ``--skip_parts``):

  redraw     the base task draws wheel friction and the encoder bias once per
             RUN (``startup``); they are re-drawn per episode instead.
  obs_delay  sensor latency: IMU and joint terms of the actor arrive 0 or 1
             policy step (0 / 20 ms) late, lag held with p 0.5. Applied before
             the history buffer, so the history is the delayed stream.
  motor      DC-motor envelope per episode (adapt.s2r.motor_envelope): torque
             constant x0.9 .. 1.1 per joint, supply voltage x0.85 .. 1.05 per
             robot on stall torque AND no-load speed. The wheels' no-load
             speed caps rolling speed, so this is the top-speed sag.
  leg_pd     leg-only kp x0.9 .. 1.1, kd x0.75 .. 1.25 per joint and episode
             (adapt.s2r.leg_pd_gains); the wheel velocity loop is untouched.
  joint_dyn  joint Coulomb friction (absolute, per joint type), viscous
             damping x0.5 .. 2 per episode, and armature x0.8 .. 1.2 per run.
             The wheel damping is the term that sets free-spin top speed.
  rolling    wheel contacts go from condim 3 to 6 (the base collision cfg
             drops the MJCF's torsional / rolling friction) and both are drawn
             per episode: rolling 0.0005 .. 0.005 m, i.e. a rolling-resistance
             coefficient 0.006 .. 0.058 on the 0.086 m wheel.
  act_delay  leg command delay widened to 0 .. 8 physics steps (0 .. 40 ms)
             and the wheels delayed 0 .. 4 (they share the bus); the lag is
             re-drawn once per policy step and held with p 0.75, so latency
             is a jittered constant rather than per-substep reshuffling. The
             floor is 0 so the same policy also sees a delay-free simulator
             (the stack's sim2sim replay applies none).
             The stack's ``--max_delay`` still overrides every delayed group.
  wheel_pd   wheel velocity-loop gain kd x0.7 .. 1.3 per wheel and episode:
             the real drive's velocity loop is not the sim's kd 0.5.
  wheel_radius  wheel contact radius x0.98 .. 1.02 per wheel and episode
             (tyre wear and compression); unequal wheels pull the heading at
             speed and bias every speed inferred from wheel rates.
  link_mass  leg and wheel link masses x0.9 .. 1.1 per run (CAD vs real).

Opt-in parts, not in any recipe (``add=`` / ``--add_parts``):

  imu_bias   per-episode IMU bias: gyro +-0.03 rad/s, gravity +-0.03 (about
             1.7 deg of mounting tilt). Changes the actor noise class, which
             changes the noise block the stack writes into deploy.yaml.
  power_cap  penalty on mechanical power above ``POWER_CAP_W`` (a placeholder:
             set it to the pack's current limit x bus voltage once measured).

``vx_curriculum`` (off by default, any recipe) swaps the twist command for the
grid-adaptive (vx, wz) curriculum in ``adapt.curriculum`` and drops the base
task's terrain-keyed ``speed_levels`` ceiling, which it replaces.

``restrict_terrains`` (``--terrains``, any recipe) keeps only the terrain
columns of some families (``TERRAIN_GROUPS``: flat, rough, slopes, obstacles):
one family per DAgger expert.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import math
import re

import torch

from mjlab.envs.mdp import dr
from mjlab.envs.mdp.terminations import nan_detection
from mjlab.managers import TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as mjlab_mdp
from mjlab.terrains import HfDiscreteObstaclesTerrainCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.utils.noise.noise_cfg import NoiseModelWithAdditiveBiasCfg

from adapt import s2r
from adapt.curriculum import grid_command_cfg
from adapt.metrics import power_w

RECIPES = ("stock", "target", "target_s2r")

TRUNK_KG = 7.312  # nominal trunk mass; the payload alpha is relative to it
PAYLOAD_KG = (-1.0, 12.0)
COM_XY_M = 0.07
COM_Z_M = (-0.03, 0.14)
VY_MAX = 1.5
WZ_MAX = 2.0
PUSH_Y_MPS = 1.2
TILT_DEG = 70.0

OBSTACLE_M = (0.02, 0.10)  # bump/pit height at difficulty 0 .. 1
# Weights are starting points to tune: rewards are summed per step, tracking
# terms are ~1.0, so power 500 W x 5e-5 = 0.025 costs ~2.5% of perfect tracking.
SELF_CONTACT_WEIGHT = -1.0
POWER_WEIGHT = -5.0e-5
JOINT_LIMIT_WEIGHT = -1.0

LEGS = ("FL", "FR", "RL", "RR")
LEG_JOINTS = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
# Collision geoms of each leg that can reach a neighbour, and the neighbours.
_LEG_GEOMS = ("thigh_collision1", "calf_collision2", "calf_collision3", "wheel_collision")
_NEIGHBOURS = (("FL", "FR"), ("RL", "RR"), ("FL", "RL"), ("FR", "RR"))
SELF_PAIRS = tuple(
    (f"{a}_{g}", f"{b}_{h}") for a, b in _NEIGHBOURS for g in _LEG_GEOMS for h in _LEG_GEOMS
) + tuple((f"{leg}_{g}", "trunk_collision") for leg in LEGS for g in _LEG_GEOMS[1:])

# --- SIM-TO-REAL RANGES (justification: claude_reports, task 3) ---
OBS_DELAY_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
OBS_DELAY_MAX = 1          # policy steps (20 ms)
OBS_DELAY_HOLD = 0.5
MOTOR_STRENGTH = (0.9, 1.1)
MOTOR_VOLTAGE = (0.85, 1.05)
LEG_KP = (0.9, 1.1)
LEG_KD = (0.75, 1.25)
JOINT_FRICTION_NM = {      # Coulomb friction, absolute; MJCF nominal 0.2 everywhere
    ".*_hip_joint": (0.05, 0.4),
    ".*_thigh_joint": (0.05, 0.4),
    ".*_calf_joint": (0.1, 0.8),   # extra 2:1 stage after the motor
    ".*_wheel_joint": (0.05, 0.4),
}
JOINT_DAMPING_SCALE = (0.5, 2.0)
JOINT_ARMATURE_SCALE = (0.8, 1.2)
WHEEL_GEOMS = r".*_wheel_collision"
WHEEL_TORSION_M = (0.005, 0.03)
WHEEL_ROLLING_M = (0.0005, 0.005)
LEG_DELAY_SUBSTEPS = (0, 8)
WHEEL_DELAY_SUBSTEPS = (0, 4)
DELAY_HOLD = 0.75
WHEEL_KD = (0.7, 1.3)
WHEEL_RADIUS_SCALE = (0.98, 1.02)
LINK_BODIES = (r".*_(hip|thigh|calf)_link", r".*_wheel")
LINK_MASS_SCALE = (0.9, 1.1)
GYRO_BIAS = 0.03           # rad/s, before the 0.25 obs scale
GRAVITY_BIAS = 0.03
POWER_CAP_W = 1500.0       # PLACEHOLDER until the pack's current limit is measured
POWER_CAP_WEIGHT = -1.0


def _alpha(kg: float) -> float:
    """Log-scale mass parameter: trunk mass multiple = e^(2 alpha)."""
    return 0.5 * math.log((TRUNK_KG + kg) / TRUNK_KG)


def _set_params(term, **params) -> None:
    term.params = {**term.params, **params}


def _require(mapping, key: str, what: str):
    item = mapping.get(key)
    if item is None:
        raise SystemExit(f"[recipe] base task has no {what} {key!r}")
    return item


# --- RECIPE PARTS ---
def _speed(cfg, vx_max: float) -> None:
    _set_params(_require(cfg.curriculum, "speed_levels", "curriculum term"), x_max=vx_max)
    # std_max = k * x_max, the base task's own rule (k from its x_max = 1.0 values).
    for name, k in (("track_lin_vel_x", 0.4), ("track_avg_lin_vel_xy", 0.27)):
        term = cfg.rewards.get(name)
        if term is not None:
            _set_params(term, std_max=k * vx_max)
    progress = cfg.rewards.get("directional_progress")
    if progress is not None:
        _set_params(progress, max_progress_rate=max(3.0, vx_max))
    # Divergence guard stays well above any commanded speed.
    guard = cfg.terminations.get("bad_root_state")
    if guard is not None:
        _set_params(guard, max_lin_vel=max(12.0, 3.0 * vx_max))


def _turning(cfg, vy_max: float = VY_MAX) -> None:
    twist = _require(cfg.commands, "twist", "command")
    twist.ranges.lin_vel_y = (-vy_max, vy_max)
    twist.ranges.ang_vel_z = (-WZ_MAX, WZ_MAX)
    # Base kernels: std_max 0.25 at a 1.0 ceiling; keep the same ratio.
    for name, ceiling in (("track_lin_vel_y", vy_max), ("track_ang_vel_z", WZ_MAX)):
        term = cfg.rewards.get(name)
        if term is not None:
            _set_params(term, std_max=0.25 * ceiling)


def _push(cfg) -> None:
    push = _require(cfg.events, "push_robot", "event")
    ranges = dict(push.params["velocity_range"])
    ranges["y"] = (-PUSH_Y_MPS, PUSH_Y_MPS)
    _set_params(push, velocity_range=ranges)


def _payload(cfg) -> None:
    _set_params(
        _require(cfg.events, "base_inertia", "event"),
        alpha_range=(_alpha(PAYLOAD_KG[0]), _alpha(PAYLOAD_KG[1])),
        t1_range=(-COM_XY_M, COM_XY_M),
        t2_range=(-COM_XY_M, COM_XY_M),
        t3_range=COM_Z_M,
    )


def _tilt(cfg) -> None:
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=mjlab_mdp.bad_orientation,
        params={"limit_angle": math.radians(TILT_DEG)},
    )


def _terrain(cfg) -> None:
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain else None
    if gen is None or "drop2m" not in gen.sub_terrains:
        raise SystemExit("[recipe] base terrain has no 'drop2m' column to replace")
    drop = gen.sub_terrains.pop("drop2m")
    # Same density as mjlab's preset (40 obstacles per 8 m tile), scaled to the tile.
    per_m2 = 40 / 64.0
    gen.sub_terrains["obstacles"] = HfDiscreteObstaclesTerrainCfg(
        proportion=drop.proportion,
        obstacle_height_mode="choice",  # bumps and pits of h and h/2
        obstacle_width_range=(0.3, 1.0),
        obstacle_height_range=OBSTACLE_M,
        num_obstacles=int(per_m2 * gen.size[0] * gen.size[1]),
        platform_width=3.0,
        horizontal_scale=0.2,  # the base's contact-budget bound for heightfields
    )


# --- SELF-COLLISION ---
def _spec_with_self_pairs(spec_fn):
    """Robot spec plus explicit contact pairs (module-level so it pickles)."""
    spec = spec_fn()
    for g1, g2 in SELF_PAIRS:
        spec.add_pair(geomname1=g1, geomname2=g2, condim=1)
    return spec


def self_contact(env, sensor_names: tuple[str, ...]) -> torch.Tensor:
    """Number of self-contact sensors firing this step (0 = clean)."""
    total = torch.zeros(env.num_envs, device=env.device)
    for name in sensor_names:
        total += (env.scene[name].data.found > 0).any(-1).float()
    return total


def _self_collision(cfg) -> None:
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = dataclasses.replace(
        robot, spec_fn=functools.partial(_spec_with_self_pairs, robot.spec_fn)
    )
    sensors = [
        ContactSensorCfg(
            name=f"self_{a}_{b}",
            primary=ContactMatch(mode="subtree", pattern=f"{a}_thigh_link", entity="robot"),
            secondary=ContactMatch(mode="subtree", pattern=f"{b}_thigh_link", entity="robot"),
            fields=("found",),
            reduce="none",
        )
        for a, b in _NEIGHBOURS
    ] + [
        ContactSensorCfg(
            name=f"self_{leg}_trunk",
            primary=ContactMatch(mode="subtree", pattern=f"{leg}_calf_link", entity="robot"),
            secondary=ContactMatch(mode="geom", pattern="trunk_collision", entity="robot"),
            fields=("found",),
            reduce="none",
        )
        for leg in LEGS
    ]
    cfg.scene.sensors = (cfg.scene.sensors or ()) + tuple(sensors)
    cfg.rewards["self_collision"] = RewardTermCfg(
        func=self_contact,
        weight=SELF_CONTACT_WEIGHT,
        params={"sensor_names": tuple(s.name for s in sensors)},
    )


# --- ENERGY AND LIMITS ---
def _power(cfg) -> None:
    cfg.rewards["power"] = RewardTermCfg(func=power_w, weight=POWER_WEIGHT, params={})


def _joint_limits(cfg) -> None:
    cfg.rewards["joint_limits"] = RewardTermCfg(
        func=mjlab_mdp.joint_pos_limits,
        weight=JOINT_LIMIT_WEIGHT,
        # Legs only: the wheels are continuous joints with no range.
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)},
    )


def _nan_reset(cfg) -> None:
    cfg.terminations["nan_reset"] = TerminationTermCfg(func=nan_detection)


# --- SIM-TO-REAL ---
def _redraw(cfg) -> None:
    for name in ("foot_friction", "encoder_bias"):
        term = cfg.events.get(name)
        if term is not None and term.mode == "startup":
            cfg.events[name] = dataclasses.replace(term, mode="reset")


def _obs_delay(cfg) -> None:
    terms = cfg.observations["actor"].terms
    for name in OBS_DELAY_TERMS:
        term = _require(terms, name, "actor obs term")
        term.delay_min_lag = 0
        term.delay_max_lag = OBS_DELAY_MAX
        term.delay_hold_prob = OBS_DELAY_HOLD


def _motor(cfg) -> None:
    cfg.events["motor_envelope"] = EventTermCfg(
        func=s2r.motor_envelope,
        mode="reset",
        params={"strength_range": MOTOR_STRENGTH, "voltage_range": MOTOR_VOLTAGE},
    )


def _leg_pd(cfg) -> None:
    cfg.events["leg_pd_gains"] = EventTermCfg(
        func=s2r.leg_pd_gains,
        mode="reset",
        params={"kp_range": LEG_KP, "kd_range": LEG_KD},
    )


def _joint_dyn(cfg) -> None:
    joints = SceneEntityCfg("robot", joint_names=(".*_joint",))
    cfg.events["joint_friction"] = EventTermCfg(
        func=dr.joint_friction,
        mode="reset",
        params={"asset_cfg": joints, "ranges": dict(JOINT_FRICTION_NM), "operation": "abs"},
    )
    cfg.events["joint_damping"] = EventTermCfg(
        func=dr.joint_damping,
        mode="reset",
        params={"asset_cfg": joints, "ranges": JOINT_DAMPING_SCALE, "operation": "scale"},
    )
    # Armature needs a set_const_0 recompute: once per run, not per episode.
    cfg.events["joint_armature"] = EventTermCfg(
        func=dr.joint_armature,
        mode="startup",
        params={"asset_cfg": joints, "ranges": JOINT_ARMATURE_SCALE, "operation": "scale"},
    )


def _rolling(cfg) -> None:
    robot = cfg.scene.entities["robot"]
    wheel = "FL_wheel_collision"
    collisions = []
    for col in robot.collisions:
        if isinstance(col.condim, dict) and any(re.fullmatch(k, wheel) for k in col.condim):
            condim = {k: (6 if re.fullmatch(k, wheel) else v) for k, v in col.condim.items()}
            col = dataclasses.replace(col, condim=condim)
        collisions.append(col)
    if collisions == list(robot.collisions):
        raise SystemExit("[recipe] no per-geom condim entry for the wheels to raise to 6")
    cfg.scene.entities["robot"] = dataclasses.replace(robot, collisions=tuple(collisions))
    wheels = SceneEntityCfg("robot", geom_names=(WHEEL_GEOMS,))
    for name, axis, rng in (("wheel_torsion", 1, WHEEL_TORSION_M), ("wheel_rolling", 2, WHEEL_ROLLING_M)):
        cfg.events[name] = EventTermCfg(
            func=dr.geom_friction,
            mode="reset",
            params={"asset_cfg": wheels, "ranges": rng, "operation": "abs", "axes": [axis],
                    "shared_random": True},  # a surface property: one value per robot
        )


def _act_delay(cfg) -> None:
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    acts = []
    for act in art.actuators:
        is_wheel = all("wheel" in e for e in act.target_names_expr)
        lo, hi = WHEEL_DELAY_SUBSTEPS if is_wheel else LEG_DELAY_SUBSTEPS
        acts.append(dataclasses.replace(
            act,
            delay_min_lag=lo,
            delay_max_lag=hi,
            delay_update_period=cfg.decimation,  # re-drawn once per policy step
            delay_hold_prob=DELAY_HOLD,
        ))
    robot = dataclasses.replace(robot, articulation=dataclasses.replace(art, actuators=tuple(acts)))
    cfg.scene.entities["robot"] = robot


def _wheel_pd(cfg) -> None:
    cfg.events["wheel_pd_gains"] = EventTermCfg(
        func=s2r.leg_pd_gains,  # same term, scoped to the wheel group by its pattern
        mode="reset",
        params={"kp_range": (1.0, 1.0), "kd_range": WHEEL_KD, "joint_pattern": r".*_wheel_joint"},
    )


def _wheel_radius(cfg) -> None:
    cfg.events["wheel_radius"] = EventTermCfg(
        func=dr.geom_size,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", geom_names=(WHEEL_GEOMS,)),
                "ranges": WHEEL_RADIUS_SCALE, "operation": "scale", "axes": [0]},  # cylinder radius
    )


def _link_mass(cfg) -> None:
    # set_const recompute: once per run.
    cfg.events["link_mass"] = EventTermCfg(
        func=dr.body_mass,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=LINK_BODIES),
                "ranges": LINK_MASS_SCALE, "operation": "scale"},
    )


def _imu_bias(cfg) -> None:
    terms = cfg.observations["actor"].terms
    for name, bias in (("base_ang_vel", GYRO_BIAS), ("projected_gravity", GRAVITY_BIAS)):
        term = _require(terms, name, "actor obs term")
        term.noise = NoiseModelWithAdditiveBiasCfg(
            noise_cfg=term.noise, bias_noise_cfg=UniformNoiseCfg(n_min=-bias, n_max=bias)
        )


def power_over_cap(env, cap_w: float) -> torch.Tensor:
    """Mechanical power above the pack's limit, as a fraction of the limit."""
    return (power_w(env) - cap_w).clamp(min=0.0) / cap_w


def _power_cap(cfg) -> None:
    cfg.rewards["power_cap"] = RewardTermCfg(
        func=power_over_cap, weight=POWER_CAP_WEIGHT, params={"cap_w": POWER_CAP_W}
    )


# --- CURRICULUM ---
def _vx_curriculum(cfg, vx_max: float) -> None:
    twist = _require(cfg.commands, "twist", "command")
    cfg.commands["twist"] = grid_command_cfg(twist, vx_range=(-1.0, vx_max))
    cfg.curriculum.pop("speed_levels", None)


# --- ENTRY POINTS ---
PARTS = {
    "speed": _speed,
    "turning": _turning,
    "push": _push,
    "payload": _payload,
    "tilt": _tilt,
    "terrain": _terrain,
    "self_collision": _self_collision,
    "power": _power,
    "joint_limits": _joint_limits,
    "nan_reset": _nan_reset,
    "redraw": _redraw,
    "obs_delay": _obs_delay,
    "motor": _motor,
    "leg_pd": _leg_pd,
    "joint_dyn": _joint_dyn,
    "rolling": _rolling,
    "act_delay": _act_delay,
    "wheel_pd": _wheel_pd,
    "wheel_radius": _wheel_radius,
    "link_mass": _link_mass,
    "imu_bias": _imu_bias,
    "power_cap": _power_cap,
}
TARGET_PARTS = ("speed", "turning", "push", "payload", "tilt", "terrain", "self_collision",
                "power", "joint_limits", "nan_reset")
S2R_PARTS = ("redraw", "obs_delay", "motor", "leg_pd", "joint_dyn", "rolling", "act_delay",
             "wheel_pd", "wheel_radius", "link_mass")
OPTIONAL_PARTS = ("imu_bias", "power_cap")  # opt-in only, see the module docstring
RECIPE_PARTS = {"stock": (), "target": TARGET_PARTS, "target_s2r": TARGET_PARTS + S2R_PARTS}


def apply_recipe(env_cfg, name: str, vx_max: float = 3.0, skip=(), vx_curriculum: bool = False,
                 add=(), vy_max: float = VY_MAX):
    """Return a copy of the base env cfg with the recipe applied.

    ``skip`` names parts of the recipe to leave out; ``add`` names extra parts
    (e.g. the opt-in ones) to apply after it; ``vx_curriculum`` adds the
    grid-adaptive command curriculum on top of any recipe.
    """
    if name not in RECIPES:
        raise SystemExit(f"[recipe] unknown recipe {name!r}; choose from {RECIPES}")
    unknown = (set(skip) | set(add)) - set(PARTS)
    if unknown:
        raise SystemExit(f"[recipe] unknown parts {sorted(unknown)}; choose from {sorted(PARTS)}")
    cfg = copy.deepcopy(env_cfg)
    for part in RECIPE_PARTS[name]:
        if part in skip:
            continue
        if part == "speed":
            _speed(cfg, vx_max)
        elif part == "turning":
            _turning(cfg, vy_max)
        else:
            PARTS[part](cfg)
    for part in add:
        if part in RECIPE_PARTS[name]:
            continue
        if part == "speed":
            _speed(cfg, vx_max)
        elif part == "turning":
            _turning(cfg, vy_max)
        else:
            PARTS[part](cfg)
    if vx_curriculum:
        _vx_curriculum(cfg, vx_max)
    return cfg


def recipe_suffix(name: str, vx_curriculum: bool = False) -> str:
    """Task-id segment for a recipe ('' for stock); no dashes, as in task_suffix."""
    base = "" if name == "stock" else "".join(p.capitalize() for p in name.split("_"))
    return base + ("Vxc" if vx_curriculum else "")


# --- TERRAIN FAMILIES (DAgger experts) ---
# family -> sub-terrain columns it covers (the base's cliff column, or the
# recipe's obstacles column that replaces it, counts as "obstacles").
TERRAIN_GROUPS = {
    "flat": ("flat",),
    "rough": ("random_rough",),
    "slopes": ("hf_pyramid_slope", "hf_pyramid_slope_inv"),
    "obstacles": ("obstacles", "drop2m"),
}


def terrain_names(groups) -> tuple[str, ...]:
    unknown = set(groups) - set(TERRAIN_GROUPS)
    if unknown:
        raise SystemExit(f"[recipe] unknown terrain families {sorted(unknown)}; "
                         f"choose from {sorted(TERRAIN_GROUPS)}")
    return tuple(n for g in groups for n in TERRAIN_GROUPS[g])


def restrict_terrains(cfg, groups) -> None:
    """Keep only the sub-terrain columns of the given families, in place."""
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain else None
    if gen is None:
        raise SystemExit("[recipe] the task has no terrain generator to restrict")
    keep = terrain_names(groups)
    gen.sub_terrains = {k: v for k, v in gen.sub_terrains.items() if k in keep}
    if not gen.sub_terrains:
        raise SystemExit(f"[recipe] no sub-terrain left for families {list(groups)}")


def terrain_columns(cfg) -> list[str]:
    """Sub-terrain name of each terrain column (curriculum layout: one per type)."""
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain else None
    return list(gen.sub_terrains) if gen is not None else []
