"""Official dark-main contract loader, scene builder, and hardware actuator wrapper."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import yaml

DARK_MAIN = Path(__file__).resolve().parent / "vendor_dark_main"
DARK_SCRIPTS = DARK_MAIN / "scripts"
DARK_XMLS = DARK_MAIN / "xterra_loco/mjlab/assets/dhav1w/xmls"
SCENE_FLAT = DARK_XMLS / "scene_flat.xml"
SCENE_UNEVEN = DARK_XMLS / "scene_uneven.xml"
SCENE_STAIRS = DARK_XMLS / "scene_stairs.xml"

if str(DARK_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(DARK_SCRIPTS))

import eval_policy_dhav1w as official_eval  # noqa: E402
import sim2sim_mujoco_dhav1w as drv  # noqa: E402
from _contacts import ContactProbe, SelfContactProbe  # noqa: E402
from _scene_load import PAYLOAD_BODY, PAYLOAD_HALF_SIZE  # noqa: E402

LEGS = ("FL", "FR", "RL", "RR")
JOINT_GROUP = np.array([0, 1, 2, 3] * 4, dtype=np.int32)  # 0:hip, 1:thigh, 2:calf, 3:wheel


def load_deploy_yaml(deploy_path: str | Path) -> dict[str, Any]:
    """Load deploy.yaml using PyYAML."""
    with open(deploy_path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def infer_vmax(deploy_cfg: dict[str, Any], override: float | None = None) -> float:
    """Resolve forward speed command ceiling from CLI override or deploy.yaml."""
    if override is not None:
        return float(override)
    if "vx_max" in deploy_cfg:
        return float(deploy_cfg["vx_max"])
    commands = deploy_cfg.get("commands") or {}
    if "vx_max" in commands:
        return float(commands["vx_max"])
    twist = deploy_cfg.get("twist_command") or {}
    lin_x = twist.get("lin_vel_x")
    if isinstance(lin_x, (list, tuple)) and len(lin_x) == 2:
        return float(lin_x[1])
    return 3.0


def infer_obs_noise(deploy_cfg: dict[str, Any]) -> dict[str, float]:
    """Read per-term uniform noise magnitudes from deploy.yaml, with official fallbacks."""
    defaults = {
        "base_ang_vel": 0.2,
        "projected_gravity": 0.05,
        "joint_pos_rel": 0.01,
        "joint_vel_rel": 0.5,
    }
    for term in deploy_cfg.get("observations") or []:
        name = term.get("name")
        noise = term.get("noise") or {}
        if name in defaults and "n_max" in noise:
            defaults[name] = float(noise["n_max"])
    return defaults


def build_official_runtime(
    policy_path: str | Path,
    deploy_path: str | Path,
    *,
    label: str = "candidate",
) -> official_eval.PolicyRuntime:
    """Build PolicyRuntime strictly via dark-main's official contract."""
    args = SimpleNamespace(actuator_model="p50", actuator_report=False)
    rt = official_eval.build_runtime(
        label=label,
        policy_path=str(policy_path),
        deploy_override=str(deploy_path),
        legacy=False,
        actuator_args=args,
    )
    return rt


def reset_policy_state(rt: official_eval.PolicyRuntime, deploy_cfg: dict[str, Any]) -> None:
    """Reset stateful TorchScript policies if deploy.yaml declares reset_required."""
    state_cfg = deploy_cfg.get("policy_state") or {}
    if state_cfg.get("reset_required") and hasattr(rt.policy, "reset"):
        rt.policy.reset()


def resolve_scene_path(terrain_name: str) -> Path:
    """Map terrain name to official dark-main scene XML."""
    mapping = {
        "flat": SCENE_FLAT,
        "uneven": SCENE_UNEVEN,
        "stairs": SCENE_STAIRS,
    }
    if terrain_name not in mapping:
        raise ValueError(f"Unknown terrain {terrain_name!r}; expected one of {tuple(mapping)}")
    return mapping[terrain_name]


def build_randomized_model(
    terrain: str,
    world: dict[str, Any],
    *,
    wheel_radius: float = drv.WHEEL_RADIUS,
) -> mujoco.MjModel:
    """Compile official dark-main scene XML with rigid payload, bumps, obstacles, and world physics."""
    scene_path = resolve_scene_path(terrain)
    spec = mujoco.MjSpec.from_file(str(scene_path))

    payload_kg = float(world.get("payload_kg", 0.0) or 0.0)
    if payload_kg > 0.0:
        base = spec.body("base")
        if base is None:
            raise RuntimeError(f"{scene_path}: no body named 'base'")
        com = [
            float(world.get("payload_x", 0.0)),
            float(world.get("payload_y", 0.0)),
            float(world.get("payload_z", 0.10)),
        ]
        body = base.add_body(name=PAYLOAD_BODY, pos=com)
        geom = body.add_geom(
            name=f"{PAYLOAD_BODY}_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(PAYLOAD_HALF_SIZE),
            contype=0,
            conaffinity=0,
            rgba=[0.9, 0.4, 0.1, 1.0],
        )
        geom.mass = payload_kg

    bumps_m = float(world.get("bumps_m", 0.0) or 0.0)
    if bumps_m > 0.0:
        rng = np.random.default_rng(int(world.get("seed", 0)) + 101)
        x_pos = float(world.get("bumps_x0", 4.0))
        x_end = float(world.get("bumps_x1", 110.0))
        while x_pos < x_end:
            x_pos += float(rng.uniform(0.35, 0.95))
            height = float(rng.uniform(0.45, 1.0)) * bumps_m
            radius = max(height, 0.05)
            geom = spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[radius, 2.2, 0.0],
                pos=[x_pos, float(rng.uniform(-0.4, 0.4)), height - radius],
                quat=[0.7071068, 0.7071068, 0.0, 0.0],
                contype=1,
                conaffinity=1,
                condim=6,
                friction=[0.8, 0.02, 0.01],
            )
            geom.rgba = [0.5, 0.5, 0.55, 1.0]

    obstacle_m = float(world.get("obstacle_m", 0.0) or 0.0)
    obstacle_count = int(world.get("obstacle_count", 0) or 0)
    if obstacle_m > 0.005 and obstacle_count > 0:
        rng = np.random.default_rng(int(world.get("seed", 0)) + 202)
        for _ in range(obstacle_count):
            height = obstacle_m * float(rng.uniform(0.6, 1.0))
            half_x = float(rng.uniform(0.15, 0.30))
            half_y = float(rng.uniform(0.25, 0.50))
            geom = spec.worldbody.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[half_x, half_y, height / 2.0],
                pos=[float(rng.uniform(5.0, 55.0)), float(rng.uniform(-0.4, 0.4)), height / 2.0],
                contype=1,
                conaffinity=1,
                condim=6,
                friction=[0.8, 0.02, 0.01],
            )
            geom.rgba = [0.6, 0.45, 0.35, 1.0]

    model = spec.compile()

    for leg in LEGS:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_wheel_collision")
        if gid >= 0:
            if "mu" in world:
                model.geom_friction[gid, 0] = float(world["mu"])
            if "c_r" in world:
                model.geom_friction[gid, 2] = float(world["c_r"]) * wheel_radius
            if "softness_s" in world:
                model.geom_solref[gid, 0] = float(world["softness_s"])

    if "link_mass" in world:
        factor = float(world["link_mass"])
        payload_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PAYLOAD_BODY)
        for bid in range(1, model.nbody):
            if bid != payload_bid:
                model.body_mass[bid] *= factor
                model.body_inertia[bid] *= factor

    leg_dofs = [
        model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
        for name in drv.POLICY_JOINT_NAMES
        if not name.endswith("_wheel_joint")
    ]
    for j_idx, dof in enumerate(leg_dofs):
        if "joint_friction" in world:
            model.dof_frictionloss[dof] = float(world["joint_friction"]) * (
                2.0 if j_idx % 3 == 2 else 1.0
            )
        if "joint_damping" in world:
            model.dof_damping[dof] *= float(world["joint_damping"])
        if "armature" in world:
            model.dof_armature[dof] *= float(world["armature"])

    slope_rad = math.radians(float(world.get("slope_deg", 0.0) or 0.0))
    side_rad = math.radians(float(world.get("side_deg", 0.0) or 0.0))
    if slope_rad or side_rad:
        gravity = np.array([0.0, 0.0, -9.81], dtype=np.float64)
        rot_y = np.array(
            [
                [math.cos(slope_rad), 0.0, math.sin(slope_rad)],
                [0.0, 1.0, 0.0],
                [-math.sin(slope_rad), 0.0, math.cos(slope_rad)],
            ]
        )
        rot_x = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(side_rad), -math.sin(side_rad)],
                [0.0, math.sin(side_rad), math.cos(side_rad)],
            ]
        )
        model.opt.gravity[:] = rot_y @ rot_x @ gravity

    return model


# Real leg motor: quadratic P50 torque-speed curve, identical to code/training_envs/actuator_p50.py.
#   tau_hip(|w|)  = clamp(53.34 - 0.9759*|w| - 0.04997*w^2, 0, 38.71)   [N.m, rad/s at the joint]
#   tau_knee(|w|) = 2 * tau_hip(2*|w|)                                   (calf: 2:1 reduction)
# The limit is symmetric in all four quadrants (it does not depend on the sign of torque * speed).
P50_PLATEAU_NM = 38.71
P50_A, P50_B, P50_C = 53.34, 0.9759, 0.04997
# Real wheel no-load speed, rad/s. Scenarios set world["wheel_wmax"] (33-35); this is the fallback.
WHEEL_WMAX_DEFAULT = 34.0
_PLANT_DESCRIBED = False        # the plant line is printed once per process, not once per scenario


def p50_leg_limit(dq: np.ndarray) -> np.ndarray:
    """Joint-side torque limit of the P50 curve for all 16 joints (wheel columns are not used)."""
    gear = np.where(JOINT_GROUP == 2, 2.0, 1.0)
    w_m = np.abs(dq) * gear
    return gear * np.clip(P50_A - P50_B * w_m - P50_C * w_m * w_m, 0.0, P50_PLATEAU_NM)


class HardwareActuator:
    """Real plant: quadratic P50 leg curve, linear DC wheel law with a 33-35 rad/s no-load speed.

    Per-episode derating: legs  limit * leg_kt * voltage * sag
                          wheels stall and effort * wheel_kt * voltage * sag
    The wheel no-load speed is absolute (world["wheel_wmax"], rad/s) and is not scaled by voltage or
    kt. leg_vnl, leg_gamma, brake_k, wheel_vnl and wheel_gamma belonged to the old linear law and are
    ignored.
    """

    def __init__(self, base_actuator: Any, world: dict[str, Any]) -> None:
        self.base = base_actuator
        self.is_wheel = JOINT_GROUP == 3
        n_wheel = int(self.is_wheel.sum())
        self.leg_scale = float(world.get("leg_kt", 1.0)) * float(world.get("voltage", 1.0))
        self.wheel_scale = float(world.get("wheel_kt", 1.0)) * float(world.get("voltage", 1.0))
        self.w_sat = base_actuator.sat[self.is_wheel].copy()
        self.w_eff = base_actuator.effort[self.is_wheel].copy()
        self.w_vnl = np.full(n_wheel, float(world.get("wheel_wmax", WHEEL_WMAX_DEFAULT)))
        self.sag = 1.0
        self.battery_r = float(world.get("battery_r", 0.0))
        global _PLANT_DESCRIBED
        if not _PLANT_DESCRIBED:
            _PLANT_DESCRIBED = True
            print(self.describe(), flush=True)

    def describe(self) -> str:
        """The runtime prints the base actuator's own description, which is the deploy.yaml DC law; this
        says what is actually applied on top of it."""
        return (
            f"[INFO] Plant applied: P50 leg curve ({P50_PLATEAU_NM:g} N.m plateau, hip/thigh zero at 24.33 rad/s, "
            f"calf {2 * P50_PLATEAU_NM:g} N.m / 12.17 rad/s) x leg_kt*voltage*sag; wheels keep the "
            f"{self.w_sat[0]:g} N.m DC law with no-load {self.w_vnl[0]:.1f} rad/s. The deploy.yaml leg endpoints "
            "and wheel no-load speed printed by the runtime are the base actuator and are no longer applied."
        )

    def update_sag(self, tau: np.ndarray, dq: np.ndarray) -> None:
        """Apply resistive bus-voltage sag if battery_r > 0."""
        if self.battery_r <= 0.0:
            return
        elec_power = float(np.maximum(tau * dq, 0.0).sum()) / 0.9
        self.sag = max(0.5, 1.0 - (elec_power / 48.0) * self.battery_r / 48.0)

    def clip(self, tau_desired: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """Clip desired torque: P50 curve on the 12 leg joints, DC motor law on the 4 wheels."""
        tau = np.asarray(tau_desired, dtype=np.float64)
        lim = p50_leg_limit(dq) * self.leg_scale * self.sag
        out = np.clip(tau, -lim, lim)

        sat = self.w_sat * self.wheel_scale * self.sag
        eff = self.w_eff * self.wheel_scale * self.sag
        dq_w = dq[self.is_wheel]
        v_corner = self.w_vnl * (1.0 + eff / sat)
        v_c = np.clip(dq_w, -v_corner, v_corner)
        hi = np.minimum(sat * (1.0 - v_c / self.w_vnl), eff)
        lo = np.maximum(sat * (-1.0 - v_c / self.w_vnl), -eff)
        out[self.is_wheel] = np.clip(tau[self.is_wheel], lo, hi)
        return out


__all__ = [
    "ContactProbe",
    "HardwareActuator",
    "SelfContactProbe",
    "build_official_runtime",
    "build_randomized_model",
    "drv",
    "infer_obs_noise",
    "infer_vmax",
    "load_deploy_yaml",
    "official_eval",
    "reset_policy_state",
]

