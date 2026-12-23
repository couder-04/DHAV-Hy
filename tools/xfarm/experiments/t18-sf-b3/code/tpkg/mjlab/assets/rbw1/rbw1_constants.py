"""Tloco RBV-1W (wheeled) robot constants and configuration for MJLab.

RBV 1.3 body on the 0.086 m wheel: 12 position-controlled leg joints
(hip / thigh / calf x 4) driven by the 40 N.m gear-10 actuator, plus 4
velocity-controlled wheels (14 N.m). Total mass 22.914 kg.
"""

from pathlib import Path

import mujoco

from mjlab.actuator import DcMotorActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

RBW1_XML: Path = Path(__file__).parent / "xmls" / "rbw1.xml"
assert RBW1_XML.exists(), f"RBW1 XML not found at {RBW1_XML}"


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(RBW1_XML))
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

STIFFNESS_HIP = 40.0
DAMPING_HIP = 1.0
EFFORT_HIP = 40.0
HIP_NO_LOAD_SPEED = 19.0315

STIFFNESS_KNEE = 40.0
DAMPING_KNEE = 1.0
EFFORT_KNEE = EFFORT_HIP * KNEE_REDUCTION
KNEE_NO_LOAD_SPEED = HIP_NO_LOAD_SPEED / KNEE_REDUCTION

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
#     ceiling (x RBW1_WHEEL_RADIUS 0.086 m = 3.44 m/s).
WHEEL_NO_LOAD_SPEED = 45.0
WHEEL_MAX_SPEED = 40.0
WHEEL_JOINT_FRICTIONLOSS = 0.2
# DERIVED from the two speeds above, which over-determine the joint: the viscous
# term is whatever puts the free-spin balance at WHEEL_MAX_SPEED, i.e. available
# torque exactly cancelling passive losses:
#     sat*(1 - W/v_nl) = frictionloss + damping*W
# At v_nl 45 only 14*(1 - 40/45) = 1.5556 N.m is left at 40 rad/s, so losses
# must stay under that; the result is 0.0339.
# MUST MATCH `damping` on the `wheel` joint class in xmls/rbw1.xml -- MuJoCo
# reads the XML, this constant only feeds the arithmetic above.
WHEEL_JOINT_DAMPING = (
    14.0 * (1.0 - WHEEL_MAX_SPEED / WHEEL_NO_LOAD_SPEED)
    - WHEEL_JOINT_FRICTIONLOSS
) / WHEEL_MAX_SPEED

RBW1_HIP_ACTUATOR_CFG = DcMotorActuatorCfg(
    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
    stiffness=STIFFNESS_HIP,
    damping=DAMPING_HIP,
    effort_limit=EFFORT_HIP,
    saturation_effort=EFFORT_HIP,
    velocity_limit=HIP_NO_LOAD_SPEED,
    armature=ARMATURE_LEG,
)
RBW1_KNEE_ACTUATOR_CFG = DcMotorActuatorCfg(
    target_names_expr=(".*_calf_joint",),
    stiffness=STIFFNESS_KNEE,
    damping=DAMPING_KNEE,
    effort_limit=EFFORT_KNEE,
    saturation_effort=EFFORT_KNEE,
    velocity_limit=KNEE_NO_LOAD_SPEED,
    armature=ARMATURE_LEG,
)
RBW1_WHEEL_ACTUATOR_CFG = DcMotorActuatorCfg(
    target_names_expr=(".*_wheel_joint",),
    stiffness=0.0,
    damping=WHEEL_DAMPING,
    effort_limit=EFFORT_WHEEL,
    saturation_effort=WHEEL_SATURATION_EFFORT,
    velocity_limit=WHEEL_NO_LOAD_SPEED,
    armature=ARMATURE_WHEEL,
)

RBW1_HIP_DELAYED_CFG = DcMotorActuatorCfg(
    target_names_expr=(".*_hip_joint", ".*_thigh_joint"),
    stiffness=STIFFNESS_HIP,
    damping=DAMPING_HIP,
    effort_limit=EFFORT_HIP,
    saturation_effort=EFFORT_HIP,
    velocity_limit=HIP_NO_LOAD_SPEED,
    armature=ARMATURE_LEG,
    delay_min_lag=1,
    delay_max_lag=4,
    delay_update_period=0,
)
RBW1_KNEE_DELAYED_CFG = DcMotorActuatorCfg(
    target_names_expr=(".*_calf_joint",),
    stiffness=STIFFNESS_KNEE,
    damping=DAMPING_KNEE,
    effort_limit=EFFORT_KNEE,
    saturation_effort=EFFORT_KNEE,
    velocity_limit=KNEE_NO_LOAD_SPEED,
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

RBW1_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        RBW1_HIP_ACTUATOR_CFG,
        RBW1_KNEE_ACTUATOR_CFG,
        RBW1_WHEEL_ACTUATOR_CFG,
    ),
    soft_joint_pos_limit_factor=0.9,
)

RBW1_ARTICULATION_DELAYED = EntityArticulationInfoCfg(
    actuators=(
        RBW1_HIP_DELAYED_CFG,
        RBW1_KNEE_DELAYED_CFG,
        RBW1_WHEEL_ACTUATOR_CFG,
    ),
    soft_joint_pos_limit_factor=0.9,
)


def get_rbw1_robot_cfg(delayed: bool = False) -> EntityCfg:
    return EntityCfg(
        init_state=INIT_STATE,
        collisions=(FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=RBW1_ARTICULATION_DELAYED if delayed else RBW1_ARTICULATION,
    )


RBW1_ACTION_SCALE: dict[str, float] = {
    ".*_hip_joint": 0.125,
    ".*_thigh_joint": 0.25,
    ".*_calf_joint": 0.25,
}

RBW1_WHEEL_ACTION_SCALE: dict[str, float] = {".*_wheel_joint": 5.0}

RBW1_WHEEL_VEL_LIMIT = WHEEL_NO_LOAD_SPEED

RBW1_WHEEL_RADIUS = 0.086


if __name__ == "__main__":
    import mujoco.viewer as viewer
    from mjlab.entity.entity import Entity

    robot = Entity(get_rbw1_robot_cfg())
    viewer.launch(robot.spec.compile())
