"""ISAAC SIM ONLY. Isaac Sim 5.1.0 implementation of the Backend interface in core/episode.py.

Imported by run_policy.py AFTER the SimulationApp exists. Never run on the laptop and never run on the instance by
anyone before this note was written: every Isaac call that is not certain is marked `# VERIFY ON INSTANCE`, and
scripts/api_probe.py checks that each symbol used here exists before you spend time on a long run.

Design (see SPEC.md section 6 and README "Real simulation versus approximation"):
  * Torque control: PhysX joint drives are zero (convert_robot.py). Every physics step Python computes the PD torque,
    applies the P50 envelope (core/actuator.py), and sets joint efforts.
  * Joint damping and Coulomb friction from the MJCF are applied in Python (explicit_passive = True).
  * Wheel contact friction: the wheel collider material has mu = 1 and combine mode `multiply`, the ground material
    carries the real mu, so the product is the ground mu. VERIFY ON INSTANCE that PhysX combines this way.
  * Rolling resistance: PhysX has no rolling-friction contact parameter; run_policy applies an explicit torque on
    each wheel body (core/ground.rolling_friction_torque_vec). NOTE from the MuJoCo ablation (README): this does not
    reproduce MuJoCo's contact rolling friction for this policy.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from isaacsim.core.api import World  # VERIFY ON INSTANCE
from isaacsim.core.prims import RigidPrim, SingleArticulation  # VERIFY ON INSTANCE
from isaacsim.core.utils.stage import add_reference_to_stage  # VERIFY ON INSTANCE
from isaacsim.core.utils.types import ArticulationAction  # VERIFY ON INSTANCE
import omni.usd  # noqa: E402  VERIFY ON INSTANCE

WHEELS = ("FL", "FR", "RL", "RR")


class IsaacBackend:
    explicit_passive = True

    def __init__(self, robot_usd: str, field_usd: str, contract, robot_cfg: dict, run_cfg: dict, init_z: float):
        self.c = contract
        self.dt = float(run_cfg["physics"]["dt"])
        ctx = omni.usd.get_context()
        ctx.open_stage(str(field_usd))                                        # VERIFY ON INSTANCE: the field is the base stage
        self.stage = ctx.get_stage()
        self.world = World(physics_dt=self.dt, rendering_dt=self.dt * int(run_cfg["physics"]["decimation"]),
                           stage_units_in_meters=1.0)                           # VERIFY ON INSTANCE
        add_reference_to_stage(usd_path=str(robot_usd), prim_path="/World/dhav")  # VERIFY ON INSTANCE
        self.root_path = self._find_articulation_root("/World/dhav")
        self.art = SingleArticulation(prim_path=self.root_path, name="dhav")    # VERIFY ON INSTANCE
        self.world.scene.add(self.art)                                           # VERIFY ON INSTANCE
        self.field_xf = UsdGeom.Xformable(self.stage.GetPrimAtPath("/World/Field"))
        self.wheel_contact_mode = False
        self._setup_wheel_material()
        import os
        if os.environ.get("EVAL_GROUND") == "plane":
            # A/B DIAGNOSTIC ONLY (flat ground): replace the tiled box ground by Isaac's stock ground plane with the same material
            from isaacsim.core.api.objects import GroundPlane                         # VERIFY ON INSTANCE
            self.stage.GetPrimAtPath("/World/Field/Physics/Ground").SetActive(False)
            gp = GroundPlane(prim_path="/World/ABPlane", z_position=0.0)
            mat = UsdShade.Material(self.stage.GetPrimAtPath("/World/Field/Looks/phys_base"))
            for c in Usd.PrimRange(self.stage.GetPrimAtPath("/World/ABPlane"), Usd.TraverseInstanceProxies()):
                if c.HasAPI(UsdPhysics.CollisionAPI):
                    UsdShade.MaterialBindingAPI.Apply(c).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
                    print("A/B ground plane collider:", c.GetPath(), flush=True)
        self.wheel_paths = [self._find_link(f"{w}_wheel") for w in WHEELS]
        self.base_path = self._find_link("base")
        self.mass = float(robot_cfg["body"]["total_mass_kg_mjcf"])
        self.init_z = init_z
        self._base_mass0 = None
        self.world.reset()
        self.art.initialize()                                                    # VERIFY ON INSTANCE
        self.wheels = [RigidPrim(p) for p in self.wheel_paths]                   # one prim object per wheel; VERIFY ON INSTANCE
        # A RigidPrim view of the articulation ROOT link cannot be created in 5.1 (found on the instance: 'Failed to get rigid body
        # velocities'), so the trunk force goes through the PhysX simulation interface, which takes any body path.
        from omni.physx import get_physx_simulation_interface            # VERIFY ON INSTANCE
        from pxr import PhysicsSchemaTools
        self._phys_iface = get_physx_simulation_interface()
        self._stage_id = omni.usd.get_context().get_stage_id()
        self._base_path_int = PhysicsSchemaTools.sdfPathToInt(self.base_path)
        self._base_pos = np.zeros(3)
        for w in self.wheels:
            w.initialize()
        self._wheel_contacts = None
        try:
            self._wheel_contacts = RigidPrim(
                prim_paths_expr=self.wheel_paths,
                name="wheel_contacts",
                track_contact_forces=True,
                prepare_contact_sensors=True,
                reset_xform_properties=False,
            )  # VERIFY ON INSTANCE
            self._wheel_contacts.initialize()  # VERIFY ON INSTANCE
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] wheel contact view unavailable ({exc!r}); falling back to weight/4", flush=True)
            self._wheel_contacts = None
        names = list(self.art.dof_names)                                         # VERIFY ON INSTANCE
        missing = [n for n in contract.names if n not in names]
        if missing:
            raise RuntimeError(f"articulation has no joints {missing}; got {names}")
        self.idx = np.array([names.index(n) for n in contract.names])          # policy order -> Isaac dof index
        self.inv = np.argsort(self.idx)
        self._ndof = len(names)
        self._effort = np.zeros(self._ndof)
        self._wrench = None
        self.slope_deg = 0.0
        self.flags = {}

    def configure(self, ground_models: dict, zmap=None):
        """Called by the episode before reset(): which soft-ground models are on (compliant contact is a PhysX
        material property, so it is applied here; the force-based models run in core/episode.py)."""
        self.flags = dict(ground_models)

    # ------------------------------------------------------------------ scene helpers
    def _find_articulation_root(self, under: str) -> str:
        for p in Usd.PrimRange(self.stage.GetPrimAtPath(under)):
            if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                return str(p.GetPath())
        raise RuntimeError(f"no ArticulationRootAPI under {under}: check convert_robot.py output")

    def _find_link(self, name: str) -> str:
        for p in Usd.PrimRange(self.stage.GetPrimAtPath("/World/dhav")):
            if p.GetName() == name:
                return str(p.GetPath())
        raise RuntimeError(f"link {name} not found under /World/dhav")

    def _setup_wheel_material(self):
        """One physics material per wheel, mu = 1 and combine mode multiply by default, so the ground material sets the contact mu.
        In environment mode (core/environment.py) it is the other way round: the ground is mu = 1 and each wheel's material carries
        the friction and softness of the ground UNDER that wheel, updated once per policy step by set_wheel_contact()."""
        self.wheel_mats = []
        for w in WHEELS:
            mat = UsdShade.Material.Define(self.stage, f"/World/Looks_wheel_{w}")
            prim = mat.GetPrim()
            api = UsdPhysics.MaterialAPI.Apply(prim)
            api.CreateStaticFrictionAttr(1.0)
            api.CreateDynamicFrictionAttr(1.0)
            api.CreateRestitutionAttr(0.0)
            prim.AddAppliedSchema("PhysxMaterialAPI")                                # VERIFY ON INSTANCE
            prim.CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set("multiply")  # VERIFY ON INSTANCE
            prim.CreateAttribute("physxMaterial:compliantContactStiffness", Sdf.ValueTypeNames.Float).Set(0.0)    # VERIFY ON INSTANCE
            prim.CreateAttribute("physxMaterial:compliantContactDamping", Sdf.ValueTypeNames.Float).Set(0.0)      # VERIFY ON INSTANCE
            self.wheel_mats.append(prim)
            wp = self._find_link(f"{w}_wheel")
            for c in Usd.PrimRange(self.stage.GetPrimAtPath(wp)):
                if c.HasAPI(UsdPhysics.CollisionAPI):
                    UsdShade.MaterialBindingAPI.Apply(c).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")
                    c.AddAppliedSchema("PhysxCollisionAPI")                             # VERIFY ON INSTANCE
                    c.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.005)
                    c.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)

    def configure_environment(self, env):
        """Called once by run_policy.py when a real-life environment is active. Friction then lives on the wheels."""
        self.wheel_contact_mode = bool(env is not None and (env.surface is not None or env.slip is not None))

    def set_wheel_contact(self, mu4, k4, c4):
        """Friction and spring-damper contact of the ground under each wheel. Static friction = dynamic = mu; stiffness 0 = rigid.
        VERIFY ON INSTANCE: (1) PhysX combines the two materials by 'multiply' (wheel mu x ground 1.0); (2) with a compliant wheel
        material and a rigid ground the pair is compliant with the wheel's stiffness (PhysX documents compliant contact per material;
        which of the two wins in a mixed pair is not something I verified); (3) writing USD attributes between steps reaches PhysX."""
        for i, prim in enumerate(self.wheel_mats):
            api = UsdPhysics.MaterialAPI(prim)
            api.GetStaticFrictionAttr().Set(float(mu4[i]))
            api.GetDynamicFrictionAttr().Set(float(mu4[i]))
            prim.GetAttribute("physxMaterial:compliantContactStiffness").Set(float(k4[i]))
            prim.GetAttribute("physxMaterial:compliantContactDamping").Set(float(c4[i]))

    def apply_base_force(self, f3):
        """Extra world-frame force on the trunk (air drag), applied at the base link origin for the next physics step.
        omni.physx apply_force_at_pos(stage_id, body_path_int, Float3 force, Float3 world_position, mode='Force'): signature read from the
        installed binding. VERIFY ON INSTANCE: that the force reaches the articulation root and is cleared each step."""
        import carb
        f, p = np.asarray(f3, dtype=np.float64), self._base_pos
        self._phys_iface.apply_force_at_pos(self._stage_id, self._base_path_int, carb.Float3(float(f[0]), float(f[1]), float(f[2])),
                                            carb.Float3(float(p[0]), float(p[1]), float(p[2])), "Force")

    def _set_materials(self, friction_by_name: dict, compliant: bool):
        """Rewrite the physics materials of the field for this episode. `friction_by_name` maps a material name or
        'base' to (static, dynamic, restitution)."""
        for p in Usd.PrimRange(self.stage.GetPrimAtPath("/World/Field/Looks")):
            a = p.GetAttribute("isaac_eval:material")
            if not a:
                continue
            key = "base" if p.GetName() == "phys_base" else a.Get()
            if key in friction_by_name:
                st, dy, re = friction_by_name[key]
                api = UsdPhysics.MaterialAPI(p)
                api.GetStaticFrictionAttr().Set(float(st))
                api.GetDynamicFrictionAttr().Set(float(dy))
                api.GetRestitutionAttr().Set(float(re))
            k = float(p.GetAttribute("isaac_eval:compliant_stiffness").Get() or 0.0) if compliant else 0.0
            d = float(p.GetAttribute("isaac_eval:compliant_damping").Get() or 0.0) if compliant else 0.0
            p.GetAttribute("physxMaterial:compliantContactStiffness").Set(k)       # VERIFY ON INSTANCE
            p.GetAttribute("physxMaterial:compliantContactDamping").Set(d)         # VERIFY ON INSTANCE

    def set_slope(self, slope_deg: float, pivot_x: float):
        # ops are created once (ClearXformOpOrder keeps the attributes, so adding the same op again raises; found on the instance)
        if getattr(self, "_slope_ops", None) is None:
            self.field_xf.ClearXformOpOrder()
            self._slope_ops = (self.field_xf.AddTranslateOp(opSuffix="pivot"), self.field_xf.AddRotateYOp(opSuffix="slope"),
                               self.field_xf.AddTranslateOp(opSuffix="unpivot"))
        t1, rot, t2 = self._slope_ops
        t1.Set(Gf.Vec3d(pivot_x, 0, 0))
        rot.Set(-float(slope_deg))                                                # +slope = uphill toward +x
        t2.Set(Gf.Vec3d(-pivot_x, 0, 0))
        self.slope_deg = slope_deg

    # ------------------------------------------------------------------ Backend interface
    @property
    def time(self) -> float:
        return float(self.world.current_time)                                      # VERIFY ON INSTANCE: resets with world.reset()

    def reset(self, spawn_xy, slope_deg, static_friction, dynamic_friction, restitution, mass_err_kg, com_err_m, ground_z=0.0):
        compliant = bool(self.flags.get("compliant_contact", False))
        friction_by_name = None
        self.set_slope(slope_deg, spawn_xy[0])
        fb = {"base": (static_friction, dynamic_friction, restitution)}
        if self.wheel_contact_mode:                 # environment mode: the ground is mu = 1, the wheels carry the friction
            fb = {"base": (1.0, 1.0, restitution)}
            self.set_wheel_contact([static_friction] * 4, [0.0] * 4, [0.0] * 4)
        if friction_by_name:
            fb.update(friction_by_name)
        self._set_materials(fb, compliant)
        base = self.stage.GetPrimAtPath(self.base_path)
        m = UsdPhysics.MassAPI(base)
        if self._base_mass0 is None:
            self._base_mass0 = (float(m.GetMassAttr().Get()), m.GetCenterOfMassAttr().Get(), m.GetDiagonalInertiaAttr().Get())
        m_new = max(self._base_mass0[0] + float(mass_err_kg), 0.5)
        m.GetMassAttr().Set(m_new)
        di0 = self._base_mass0[2]
        if self._base_mass0[0] > 0.0 and di0 is not None:
            k_m = m_new / self._base_mass0[0]
            m.GetDiagonalInertiaAttr().Set(type(di0)(di0[0] * k_m, di0[1] * k_m, di0[2] * k_m))
        com0 = self._base_mass0[1] if self._base_mass0[1] is not None else Gf.Vec3f(0, 0, 0)
        if com0 is not None and all(v > -1e6 for v in com0):
            m.GetCenterOfMassAttr().Set(Gf.Vec3f(*(np.asarray(com0) + np.asarray(com_err_m))))
        self.mass = float(sum(UsdPhysics.MassAPI(p).GetMassAttr().Get() or 0.0 for p in self.stage.Traverse()
                              if p.HasAPI(UsdPhysics.MassAPI) and str(p.GetPath()).startswith("/World/dhav")))
        self.world.reset()                                                          # applies mass changes, resets time; VERIFY ON INSTANCE
        a = math.radians(-slope_deg)
        quat = np.array([math.cos(a / 2), 0.0, math.sin(a / 2), 0.0])               # pitch the robot with the slope
        self.art.set_world_pose(position=np.array([spawn_xy[0], spawn_xy[1], self.init_z + ground_z]), orientation=quat)   # VERIFY ON INSTANCE
        q0 = np.zeros(self._ndof)
        q0[self.idx] = self.c.default
        self.art.set_joint_positions(q0)                                            # VERIFY ON INSTANCE
        self.art.set_joint_velocities(np.zeros(self._ndof))
        self.art.set_linear_velocity(np.zeros(3))
        self.art.set_angular_velocity(np.zeros(3))
        self._effort[:] = 0.0

    def state(self):
        q = np.asarray(self.art.get_joint_positions(), dtype=np.float64)
        dq = np.asarray(self.art.get_joint_velocities(), dtype=np.float64)
        pos, quat = self.art.get_world_pose()                                       # quat (w, x, y, z); VERIFY ON INSTANCE
        self._base_pos = np.asarray(pos, dtype=np.float64)
        lin = np.asarray(self.art.get_linear_velocity(), dtype=np.float64)           # world frame; VERIFY ON INSTANCE
        ang = np.asarray(self.art.get_angular_velocity(), dtype=np.float64)          # world frame; VERIFY ON INSTANCE
        wp, wv, ww = [], [], []
        for w in self.wheels:
            p, _ = w.get_world_poses()
            v = np.asarray(w.get_velocities())[0]                                    # (vx, vy, vz, wx, wy, wz); VERIFY ON INSTANCE
            wp.append(np.asarray(p)[0]); wv.append(v[:3]); ww.append(v[3:])
        return {"q": q[self.idx], "dq": dq[self.idx], "quat_wxyz": np.asarray(quat, dtype=np.float64),
                "ang_vel_world": ang, "lin_vel_world": lin, "pos": np.asarray(pos, dtype=np.float64),
                "wheel_pos": np.array(wp), "wheel_vel": np.array(wv), "wheel_angvel": np.array(ww)}

    def wheel_normal_loads(self):
        if self._wheel_contacts is None:
            return None
        try:
            forces = np.asarray(self._wheel_contacts.get_net_contact_forces(dt=self.dt), dtype=np.float64)  # (4, 3); VERIFY ON INSTANCE
            if forces.shape != (4, 3):
                return None
            a = math.radians(self.slope_deg)
            gn = np.array([-math.sin(a), 0.0, math.cos(a)], dtype=np.float64)
            return np.maximum(forces @ gn, 0.0)
        except Exception:  # noqa: BLE001
            return None

    def apply_torque(self, tau16):
        e = np.zeros(self._ndof)
        e[self.idx] = tau16
        self.art.apply_action(ArticulationAction(joint_efforts=e))                  # VERIFY ON INSTANCE: efforts, all dofs

    def apply_wheel_wrench(self, f43, t43):
        for w, f, t in zip(self.wheels, f43, t43):
            w.apply_forces_and_torques_at_pos(forces=np.asarray(f)[None, :], torques=np.asarray(t)[None, :],
                                              is_global=True)                        # VERIFY ON INSTANCE: signature

    def step(self, render: bool = False):
        self.world.step(render=render)

    def add_base_velocity(self, dv):
        v = np.asarray(self.art.get_linear_velocity(), dtype=np.float64) + np.asarray(dv)
        self.art.set_linear_velocity(v)                                              # VERIFY ON INSTANCE
