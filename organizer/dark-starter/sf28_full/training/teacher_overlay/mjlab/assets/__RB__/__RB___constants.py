"""__PKGN__ the robot (wheeled) robot constants and configuration for MJLab.

the robot body on the 0.086 m wheel: 12 position-controlled leg joints
(hip / thigh / calf x 4) driven by the 40 N.m gear-10 actuator, plus 4
velocity-controlled wheels (14 N.m). Total mass 22.914 kg.
"""

from dataclasses import dataclass
import math
from pathlib import Path

import mujoco
import torch

from mjlab.actuator import DcMotorActuator, DcMotorActuatorCfg
from mjlab.actuator.pd_actuator import pd_torque
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

__RBU___XML: Path = Path(__file__).parent / "xmls" / "__RB__.xml"
assert __RBU___XML.exists(), f"__RBU__ XML not found at {__RBU___XML}"


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(__RBU___XML))
    # The model file caps the wheel joints at 14 N m (actuatorfrcrange); the real wheel motor is 40 N m (user, 10 and
    # 14 Nov). With DARK_WHEEL_EFFORT set, the joint cap follows it so the file cannot silently keep 14.
    e = float(__import__("os").environ.get("DARK_WHEEL_EFFORT", "0"))
    if e > 0.0:
        for j in spec.joints:
            if j.name.endswith("_wheel_joint"):
                j.actfrcrange = [-e, e]
        for a in spec.actuators:
            if "wheel" in a.name or (a.target and "wheel" in a.target):
                a.ctrlrange = [-e, e]
    return spec


GEAR_RATIO = 10.0
KNEE_REDUCTION = 2.0

# Measured P50 quadratic leg torque-speed curve (symmetric mirrored in all 4 quadrants):
#   |tau_hip| <= max(0, min(38.71, 53.34 - 0.9759*|w| - 0.04997*w^2))
#   |tau_knee| <= 2 * tau_hip(2 * |w|)
HIP_POLY_A = 53.34
HIP_POLY_B = 0.9759
HIP_POLY_C = 0.04997

STIFFNESS_HIP = 40.0
DAMPING_HIP = 1.0
EFFORT_HIP = 38.71
HIP_NO_LOAD_SPEED = (
    -HIP_POLY_B + math.sqrt(HIP_POLY_B**2 + 4.0 * HIP_POLY_C * HIP_POLY_A)
) / (2.0 * HIP_POLY_C)

STIFFNESS_KNEE = 40.0
DAMPING_KNEE = 1.0
EFFORT_KNEE = EFFORT_HIP * KNEE_REDUCTION
KNEE_NO_LOAD_SPEED = HIP_NO_LOAD_SPEED / KNEE_REDUCTION


@dataclass(kw_only=True)
class QuadraticLegActuatorCfg(DcMotorActuatorCfg):
    """Leg actuator enforcing the symmetric mirrored P50 quadratic curve in all 4 quadrants."""

    gear_mult: float = 1.0

    def build(self, entity, target_ids, target_names):
        return QuadraticLegActuator(self, entity, target_ids, target_names)


class QuadraticLegActuator(DcMotorActuator):
    param_names = (*DcMotorActuator.param_names, "quad_gear_mult")

    @staticmethod
    def control_law(params, cmd):
        torque = pd_torque(params["stiffness"], params["damping"], cmd)
        g = params["quad_gear_mult"]
        force_limit = params["force_limit"]
        vel = cmd.vel
        scale = force_limit / (g * EFFORT_HIP)
        w_m = torch.abs(vel) * g
        poly = HIP_POLY_A - HIP_POLY_B * w_m - HIP_POLY_C * (w_m * w_m)
        tau_lim = g * torch.clamp(poly, min=0.0, max=EFFORT_HIP) * scale
        return torch.clamp(torque, min=-tau_lim, max=tau_lim)

    def __init__(self, cfg, entity, target_ids, target_names):
        super().__init__(cfg, entity, target_ids, target_names)
        self.quad_gear_mult = None

    def initialize(self, mj_model, model, data, device):
        super().initialize(mj_model, model, data, device)
        num_envs = data.nworld
        num_joints = len(self._target_names)
        self.quad_gear_mult = torch.full(
            (num_envs, num_joints),
            float(self.cfg.gear_mult),
            dtype=torch.float,
            device=device,
        )

ARMATURE_LEG = 0.013841
ARMATURE_WHEEL = 0.01

import os as _os
WHEEL_DAMPING = float(_os.environ.get("DARK_WHEEL_KD", "0.5"))   # wheel velocity-loop kd; organisers allow <= 1.5
assert WHEEL_DAMPING <= 1.5, "wheel kd above the organisers' limit of 1.5"
EFFORT_WHEEL = float(_os.environ.get("DARK_WHEEL_EFFORT", "0")) or 14.0   # starter files: 14; real motor: 40 (user); unset/0 = 14
WHEEL_SATURATION_EFFORT = EFFORT_WHEEL

# Both wheel speeds are operator spec, hence literals:
#   WHEEL_NO_LOAD_SPEED -- zero-torque intercept, carried by `velocity_limit` /
#     the action clip / deploy.yaml. Not reachable.
#   WHEEL_MAX_SPEED -- the speed the wheel actually reaches; sets the forward
#     ceiling (x __RBU___WHEEL_RADIUS 0.086 m = 3.44 m/s).
WHEEL_NO_LOAD_SPEED = 45.0
WHEEL_MAX_SPEED = 40.0
WHEEL_JOINT_FRICTIONLOSS = 0.2
# DERIVED from the two speeds above, which over-determine the joint: the viscous
# term is whatever puts the free-spin balance at WHEEL_MAX_SPEED, i.e. available
# torque exactly cancelling passive losses:
#     sat*(1 - W/v_nl) = frictionloss + damping*W
# At v_nl 45 only 14*(1 - 40/45) = 1.5556 N.m is left at 40 rad/s, so losses
# must stay under that; the result is 0.0339.
# MUST MATCH `damping` on the `wheel` joint class in xmls/__RB__.xml -- MuJoCo
# reads the XML, this constant only feeds the arithmetic above.
WHEEL_JOINT_DAMPING = (
    14.0 * (1.0 - WHEEL_MAX_SPEED / WHEEL_NO_LOAD_SPEED)
    - WHEEL_JOINT_FRICTIONLOSS
) / WHEEL_MAX_SPEED

__RBU___HIP_ACTUATOR_CFG = QuadraticLegActuatorCfg(
    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
    stiffness=STIFFNESS_HIP,
    damping=DAMPING_HIP,
    effort_limit=EFFORT_HIP,
    saturation_effort=EFFORT_HIP,
    velocity_limit=HIP_NO_LOAD_SPEED,
    gear_mult=1.0,
    armature=ARMATURE_LEG,
)
__RBU___KNEE_ACTUATOR_CFG = QuadraticLegActuatorCfg(
    target_names_expr=(".*_calf_joint",),
    stiffness=STIFFNESS_KNEE,
    damping=DAMPING_KNEE,
    effort_limit=EFFORT_KNEE,
    saturation_effort=EFFORT_KNEE,
    velocity_limit=KNEE_NO_LOAD_SPEED,
    gear_mult=KNEE_REDUCTION,
    armature=ARMATURE_LEG,
)
__RBU___WHEEL_ACTUATOR_CFG = DcMotorActuatorCfg(
    target_names_expr=(".*_wheel_joint",),
    stiffness=0.0,
    damping=WHEEL_DAMPING,
    effort_limit=EFFORT_WHEEL,
    saturation_effort=WHEEL_SATURATION_EFFORT,
    velocity_limit=WHEEL_NO_LOAD_SPEED,
    armature=ARMATURE_WHEEL,
)

__RBU___HIP_DELAYED_CFG = QuadraticLegActuatorCfg(
    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
    stiffness=STIFFNESS_HIP,
    damping=DAMPING_HIP,
    effort_limit=EFFORT_HIP,
    saturation_effort=EFFORT_HIP,
    velocity_limit=HIP_NO_LOAD_SPEED,
    gear_mult=1.0,
    armature=ARMATURE_LEG,
    delay_min_lag=1,
    delay_max_lag=4,
    delay_update_period=0,
)
__RBU___KNEE_DELAYED_CFG = QuadraticLegActuatorCfg(
    target_names_expr=(".*_calf_joint",),
    stiffness=STIFFNESS_KNEE,
    damping=DAMPING_KNEE,
    effort_limit=EFFORT_KNEE,
    saturation_effort=EFFORT_KNEE,
    velocity_limit=KNEE_NO_LOAD_SPEED,
    gear_mult=KNEE_REDUCTION,
    armature=ARMATURE_LEG,
    delay_min_lag=1,
    delay_max_lag=4,
    delay_update_period=0,
)

INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.45),
    joint_pos={
        # Hip abduction 0.0: a commanded wide stance that ground friction
        # blocks shows up as static hip torque. Stance height is then
        # 0.44049 m (FK on the compiled model, all four wheels grounded).
        "FL_hip_joint": 0.0,
        "FR_hip_joint": 0.0,
        "RL_hip_joint": 0.0,
        "RR_hip_joint": 0.0,
        "FL_thigh_joint": 0.65,
        "FR_thigh_joint": 0.65,
        "RL_thigh_joint": 0.87,
        "RR_thigh_joint": 0.87,
        "FL_calf_joint": -1.44,
        "FR_calf_joint": -1.44,
        "RL_calf_joint": -1.37528,
        "RR_calf_joint": -1.37528,
        ".*_wheel_joint": 0.0,
    },
    joint_vel={".*": 0.0},
)

_wheel_regex = "^[FR][LR]_wheel_collision$"

FULL_COLLISION = CollisionCfg(
    geom_names_expr=(".*_collision",),
    condim={_wheel_regex: 3, ".*_collision": 1},
    priority={_wheel_regex: 1},
    friction={_wheel_regex: (0.6,)},
    solimp={_wheel_regex: (0.9, 0.95, 0.023)},
    contype=1,
    conaffinity=0,
)

__RBU___ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        __RBU___HIP_ACTUATOR_CFG,
        __RBU___KNEE_ACTUATOR_CFG,
        __RBU___WHEEL_ACTUATOR_CFG,
    ),
    soft_joint_pos_limit_factor=0.9,
)

__RBU___ARTICULATION_DELAYED = EntityArticulationInfoCfg(
    actuators=(
        __RBU___HIP_DELAYED_CFG,
        __RBU___KNEE_DELAYED_CFG,
        __RBU___WHEEL_ACTUATOR_CFG,
    ),
    soft_joint_pos_limit_factor=0.9,
)


def get___RB___robot_cfg(delayed: bool = False) -> EntityCfg:
    return EntityCfg(
        init_state=INIT_STATE,
        collisions=(FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=__RBU___ARTICULATION_DELAYED if delayed else __RBU___ARTICULATION,
    )


__RBU___ACTION_SCALE: dict[str, float] = {
    ".*_hip_joint": 0.125,
    ".*_thigh_joint": 0.25,
    ".*_calf_joint": 0.25,
}

__RBU___WHEEL_ACTION_SCALE: dict[str, float] = {".*_wheel_joint": 5.0}

__RBU___WHEEL_VEL_LIMIT = WHEEL_NO_LOAD_SPEED

__RBU___WHEEL_RADIUS = 0.086


if __name__ == "__main__":
    import mujoco.viewer as viewer
    from mjlab.entity.entity import Entity

    robot = Entity(get___RB___robot_cfg())
    viewer.launch(robot.spec.compile())
