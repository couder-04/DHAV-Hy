"""mjlab scene and fixed-shape Warp tick for S4 robot training.

World mapping: surf_mu (including mu, grass and grass_mu) and grip_split_ratio set
wheel sliding friction, with distance patches (patch_count, patch_depth, patch_len_m).
surf_c_r (including c_r, grass and grass_cr) sets rolling friction. surf_sink_m
(soil_on, soil_n, soil_kc, soil_kphi, soil_c_kpa, soil_phi_deg) and softness_s set
wheel solref. wheel_radius changes the collision radius. slope_deg and side_deg
tilt the plane. payload_kg and payload_x/y/z change the base mass and CoM;
link_mass scales body masses and inertias. damping, armature and joint_friction
set joint dynamics. kp, kd, kt, voltage and battery_r set motor gains and limits;
wheel_gain, cmd_delay_ms, obs_delay_ms, jitter_ms, drop_p, smoothing, errors_on,
gyro_bias, grav_bias, grav_lag_s, joint_zero, rounding, play and flex feed SensorBatch.
push_count, push_dv, start (tilt/kick), and air_cda set external wrenches.
v_max caps commands via the planner.

With world.terrain_geometry enabled, the seeded collector provides turf, bump,
stairs, obstacles, drop deck, smooth noise and wave geometry. loop_rate sets the
policy period for the episode. The default uses the tilted plane at the nominal rate.
surf_stick_n (soil adhesion), k_hard (sampling metadata), driver and probe_on
(collector controls) are unmapped. start=1 uses S4's command at reset like start=0.
Positive payload inertia uses a diagonal parallel-axis approximation.
"""

from contextlib import AbstractContextManager
from dataclasses import dataclass, fields, replace
from importlib import import_module
from math import cos, pi

import torch
from torch import Tensor

from deep.s0.physics import BUS_VOLTAGE_V, DRIVE_EFFICIENCY, GRAVITY_M_S2, WHEEL_RADIUS_M
from deep.s1.frame_layout import FRAME_SIZE, KNEE_JOINTS, WHEEL_JOINTS
from deep.s1.physics_channels import PhysicsCalibration
from deep.s2.targets import JOINT_NAMES
from deep.s4.costs.config import FALL_TILT_RAD
from deep.s4.env.actuator_curves import joint_torque_limits_nm
from deep.s4.env.config import S4EnvConfig, WheelSpeedCapModel
from deep.s4.env.mjlab_reader import WHEEL_GEOM_NAMES, ContactSensors, MjlabReader
from deep.s4.env.mjlab_timing import MjlabTiming
from deep.s4.env.robot_environment import BackendStep
from deep.s4.env.sensor_batch import SensorBatch, belief_channels
from deep.s4.env.state_builder import CONTACT_FORCE_THRESHOLD_N, SimulatorReading
from deep.s4.env.wheel_speed import WheelCapMode, WheelSpeedCaps
from deep.s4.worlds.planner import WORLD_COLUMNS, world_column
from deep.s4.worlds.terrain import TerrainPool

_WORLD_FIELDS = (
    "geom_friction",
    "geom_solref",
    "geom_size",
    "geom_quat",
    "body_mass",
    "body_inertia",
    "body_ipos",
    "dof_damping",
    "dof_armature",
    "dof_frictionloss",
    "body_subtreemass",
    "dof_invweight0",
    "body_invweight0",
    "tendon_length0",
    "tendon_invweight0",
    "actuator_acc0",
)
_MAX_PUSHES = 6


@dataclass(frozen=True)
class MjlabBackendConfig:
    """Required reset noise and S1 options for the chosen S2 export.

    joint_reset_noise_rad : float
        Half-width of uniform noise on the 12 standing leg angles (rad).
    reset_keyframe : str
        The standing MJCF keyframe name.
    use_tick_graph : bool
        Replay the physics tick as one captured CUDA graph (faster); False launches it eagerly,
        the fallback if a capture fails on a new GPU or driver.
    """

    joint_reset_noise_rad: float
    reset_keyframe: str
    always_delay: bool
    belief_include_commands: bool
    belief_include_physics: bool
    physics_calibration: PhysicsCalibration
    use_tick_graph: bool = True
    terrain_pool: TerrainPool | None = None
    terrain_relative_calf_clearance: bool = False
    body_xz_ipsilateral_clearance: bool = False
    signed_touchdown_slip: bool = False
    wheel_cap_model_override: WheelCapMode | None = None
    continuous_obs_delay: bool = False
    imu_tilt_bias_deg: float = 0.0
    offcenter_push_share: float = 0.0
    wind_max_m_s: float = 0.0
    slip_friction_drop_max: float = 0.0
    per_joint_motor_jitter: float = 0.0
    thermal_derate_max: float = 0.0

    def with_terrain(self, terrain_pool: TerrainPool | None) -> "MjlabBackendConfig":
        """Return a copy of this configuration bound to an optional S0 terrain pool."""
        return replace(self, terrain_pool=terrain_pool)


class MjlabBackend:
    """Step a batch of independent mjlab robots through one captured policy tick."""

    wheel_speed_caps: WheelSpeedCaps | None = None

    @property
    def _terrain_relative_calf_clearance(self) -> bool:
        return self._uses_terrain_relative_calf_clearance(self.config, self.options)

    @staticmethod
    def _uses_terrain_relative_calf_clearance(
        config: S4EnvConfig, options: MjlabBackendConfig
    ) -> bool:
        return options.terrain_relative_calf_clearance or config.knee_floor_m is not None

    def __init__(  # noqa: PLR0913
        self,
        config: S4EnvConfig,
        options: MjlabBackendConfig,
        env_count: int,
        device: str,
        seed: int,
        *,
        deepak_mk9: bool = False,
    ) -> None:
        mjlab_config = import_module("deep.s4.env.mjlab_config")
        mjlab_scene = import_module("mjlab.scene")
        mjlab_sim = import_module("mjlab.sim")
        self.wp = import_module("warp")
        self.mjwarp = import_module("mujoco_warp")
        self.device = torch.device(device)
        self.env_count, self.config, self.options = env_count, config, options
        if options.joint_reset_noise_rad < 0:
            raise ValueError("joint reset noise must be nonnegative")
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.sensors = SensorBatch(
            env_count,
            config.policy_period_s,
            device,
            seed,
            always_delay=options.always_delay,
            continuous_obs_delay=options.continuous_obs_delay,
            imu_tilt_bias_deg=options.imu_tilt_bias_deg,
        )
        cfg = mjlab_config.env_cfg(config, env_count)
        cfg.scene.sensors[0].track_air_time = False  # S4StateBuilder owns stance history.
        self.scene = mjlab_scene.Scene(cfg.scene, device=device)
        terrain_pool = options.terrain_pool
        added_fields = ()
        if terrain_pool is not None:
            terrain_module = import_module("deep.s4.env.mjlab_terrain")
            terrain_module.add_terrain_geoms(self.scene.spec, terrain_pool)
            added_fields = terrain_module.TERRAIN_FIELDS
        # mujoco_warp computes geom_xpos/xmat of geoms on static world bodies only once, at
        # make_data, so writing geom_quat or body_quat later never moved them: slope tilt and S0
        # terrain primitives stayed at their build pose. Geoms on a mocap body are re-posed by
        # every kinematics call (mujoco_warp smooth.py _geom_local_to_global).
        self.scene.spec.body("terrain").mocap = True
        self.sim = mjlab_sim.Simulation(env_count, cfg.sim, spec=self.scene.spec, device=device)
        self.sim.expand_model_fields(_WORLD_FIELDS + added_fields)
        self.terrain = (
            terrain_module.MjlabTerrain(self, terrain_pool) if terrain_pool is not None else None
        )
        self.timing = MjlabTiming(self) if terrain_pool is not None else None
        self.policy_period_s = self.timing.period_s if self.timing else config.policy_period_s
        if self.timing is not None:
            self.sensors.period_s = self.timing.period_s[:, None]
        self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
        self.robot = self.scene["robot"]
        self.reader = MjlabReader(
            self.robot,
            ContactSensors(
                *(self.scene[name] for name in ("wheel_ground", "leg_ground", "self_contact"))
            ),
            config.self_clearance_margin_m,
            leg_actuator_law=config.leg_actuator_law,
            terrain_relative_calf_clearance=self._terrain_relative_calf_clearance,
            body_xz_ipsilateral_clearance=options.body_xz_ipsilateral_clearance,
            signed_touchdown_slip=options.signed_touchdown_slip,
            deepak_mk9=deepak_mk9,
        )
        self._actions = import_module("mjlab.managers.action_manager").ActionManager(
            cfg.actions, self
        )
        model = self.sim.mj_model
        self._base = model.body("robot/base").id
        self._wheel_geoms = [model.geom(f"robot/{name}").id for name in WHEEL_GEOM_NAMES]
        self._plane = model.geom("terrain").id
        joints = [model.joint(f"robot/{name}_joint").id for name in JOINT_NAMES]
        self._qpos_ids = model.jnt_qposadr[joints].tolist()
        self._dof_ids = model.jnt_dofadr[joints].tolist()
        self._legs = [index for index in range(16) if index not in (3, 7, 11, 15)]
        self._knee_ratio = torch.tensor(
            [2.0 if index in KNEE_JOINTS else 1.0 for index in self._legs], device=device
        )
        original = mjlab_config.load_robot_spec(config.robot_xml_path).compile()
        self._stand = torch.as_tensor(
            original.key(options.reset_keyframe).qpos.copy(), dtype=torch.float32, device=device
        )
        if self._stand.numel() != model.nq:
            raise ValueError("stand keyframe must cover the floating base and all robot joints")
        self._stance = torch.tensor(config.default_joint_positions_rad, device=device)
        self._default = {name: self.sim.get_default_field(name) for name in _WORLD_FIELDS[:9]}
        self.robot_mass_kg = float(model.body_mass.sum())
        self._allocate_tick_buffers(env_count, device)
        self.wheel_speed_caps = self._build_wheel_speed_caps(seed)

    def _build_wheel_speed_caps(self, seed: int) -> WheelSpeedCaps | None:
        cap = self.config.wheel_speed_cap
        if cap is None:
            return None
        wheel_actuator = self.robot.actuators[-1]
        return WheelSpeedCaps(
            cap,
            wheel_actuator.target_cap_rad_s,
            seed,
            model=self.options.wheel_cap_model_override,
        )

    def _allocate_tick_buffers(self, env_count: int, device: str) -> None:
        self.worlds = torch.zeros(env_count, len(WORLD_COLUMNS), device=device)
        self.episode_length_s = torch.zeros(env_count, device=device)
        self.elapsed_s = torch.zeros_like(self.episode_length_s)
        self.distance_m = torch.zeros_like(self.elapsed_s)
        self.push_start_s = torch.zeros(env_count, _MAX_PUSHES + 1, device=device)
        self.push_directions = torch.zeros(env_count, _MAX_PUSHES + 1, 2, device=device)
        self.push_lever_m = torch.zeros(env_count, _MAX_PUSHES + 1, 2, device=device)
        self.wind_mean_m_s = torch.zeros(env_count, 2, device=device)
        self.wind_gust_m_s = torch.zeros(env_count, 2, device=device)
        self.slip_drop_ratio = torch.zeros(env_count, 1, device=device)
        self.thermal_drop = torch.zeros(env_count, device=device)
        self.per_joint_kp_scale = [torch.ones_like(a.stiffness) for a in self.robot.actuators]
        self.per_joint_kd_scale = [torch.ones_like(a.damping) for a in self.robot.actuators]
        self.per_joint_torque_scale = [
            torch.ones_like(
                a.curve_torque_scale if hasattr(a, "curve_torque_scale") else a.force_limit
            )
            for a in self.robot.actuators
        ]
        self._wheel_indices = list(WHEEL_JOINTS)
        self.patch_signs = torch.zeros(env_count, 3, device=device)
        self.patch_slots = torch.arange(env_count, device=device)
        self.push_slots = torch.arange(_MAX_PUSHES, device=device)
        self.left = torch.tensor([True, False, True, False], device=device)
        self.last_actions = torch.zeros(env_count, 16, device=device)
        self.command = torch.zeros(env_count, 3, device=device)
        self.pose = torch.zeros_like(self.command)
        self.reset_mask = torch.zeros(env_count, dtype=torch.bool, device=device)
        self._reset_mask_wp = self.wp.from_torch(self.reset_mask, dtype=self.wp.bool)
        self._has_world_changes = torch.zeros(1, dtype=torch.int32, device=device)
        self._constants_graph = None
        self._can_skip_constants = (
            self.device.type == "cuda" and self.wp.is_conditional_graph_supported()
        )
        self.torque_scale = torch.ones(env_count, 1, device=device)
        self.speed_scale = torch.ones_like(self.torque_scale)
        self.wheel_radius = torch.full_like(self.torque_scale, WHEEL_RADIUS_M)
        self._tick_graph: torch.cuda.CUDAGraph | None = None
        self._tick_graph_instantiated = False
        self._empty_frame = torch.zeros(env_count, FRAME_SIZE, device=device)
        self._fall_cos = cos(FALL_TILT_RAD)
        self._reading: SimulatorReading | None = None
        self._observation: BackendStep | None = None

    @property
    def num_envs(self) -> int:
        """Number of worlds, as expected by mjlab's action manager."""
        return self.env_count

    def _world(self, name: str) -> Tensor:
        return world_column(self.worlds, name)

    def _uniform(self, shape: tuple[int, ...]) -> Tensor:
        return torch.rand(shape, generator=self.generator, device=self.device)

    def _write(self, field: str, ids: int | list[int] | slice, value: Tensor, mask: Tensor) -> None:
        target = getattr(self.sim.model, field)
        old = target[:, ids]
        target[:, ids] = torch.where(mask.reshape(-1, *([1] * (old.ndim - 1))), value, old)

    def set_episode_lengths(self, lengths_s: Tensor) -> None:
        """Set the merged (num_envs,) episode lengths in seconds before scheduling pushes."""
        self.episode_length_s.copy_(lengths_s)

    def set_terrain_indices(self, mask: Tensor, indices: Tensor) -> None:
        """Select the collector terrain associated with each sampled episode."""
        assert self.terrain is not None
        self.terrain.select(mask, indices)

    def apply_worlds(self, env_mask: Tensor, world_values: Tensor) -> None:
        """Apply a full (num_envs, world_size) S0/S4 tensor under a bool (num_envs,) mask."""
        self.worlds.copy_(torch.where(env_mask[:, None], world_values, self.worlds))
        w, base, wheels = self._world, self._base, self._wheel_geoms
        default = self._default
        nominal_mass = default["body_mass"] * w("link_mass")[:, None]
        payload = w("payload_kg")
        mass = nominal_mass[:, base] + payload
        offset = torch.stack((w("payload_x"), w("payload_y"), w("payload_z")), 1)
        base_com = default["body_ipos"][base]
        delta = offset - base_com
        fraction = payload.clamp_min(0) / mass
        inertia = default["body_inertia"] * w("link_mass")[:, None, None]
        box_half_sizes = delta.new_tensor((0.05, 0.05, 0.03))
        box_inertia = (box_half_sizes.square().sum() - box_half_sizes.square()) / 3
        inertia[:, base] += payload.clamp_min(0)[:, None] * (
            box_inertia
            + (1 - fraction[:, None]) * (delta.square().sum(1, keepdim=True) - delta.square())
        )
        nominal_mass[:, base] = mass
        bodies = slice(None)
        self._write("body_mass", bodies, nominal_mass, env_mask)
        self._write("body_inertia", bodies, inertia, env_mask)
        self._write("body_ipos", base, base_com + fraction[:, None] * delta, env_mask)
        self.total_mass_kg = nominal_mass.sum(1)
        for field, column in (("dof_damping", "damping"), ("dof_armature", "armature")):
            self._write(
                field, self._dof_ids, default[field][self._dof_ids] * w(column)[:, None], env_mask
            )
        self._write(
            "dof_frictionloss",
            [self._dof_ids[index] for index in self._legs],
            w("joint_friction")[:, None] * self._knee_ratio,
            env_mask,
        )

        self.wheel_radius.copy_(WHEEL_RADIUS_M * (1 + w("wheel_radius")[:, None]))
        size = default["geom_size"][wheels].expand(self.env_count, -1, -1).clone()
        size[:, :, 0] *= 1 + w("wheel_radius")[:, None]
        self._write("geom_size", wheels, size, env_mask)
        ref = default["geom_solref"][wheels].expand(self.env_count, -1, -1).clone()
        sink_m = w("surf_sink_m")
        ref[:, :, 0] = torch.where(
            sink_m > 0, ((sink_m / GRAVITY_M_S2).sqrt() / 0.95).clamp(0.002, 0.2), w("softness_s")
        )[:, None]
        self._write("geom_solref", wheels, ref, env_mask)
        pitch = -torch.deg2rad(w("slope_deg")) / 2
        roll = torch.deg2rad(w("side_deg")) / 2
        self.plane_quat = torch.stack(
            (
                pitch.cos() * roll.cos(),
                pitch.cos() * roll.sin(),
                pitch.sin() * roll.cos(),
                -pitch.sin() * roll.sin(),
            ),
            dim=1,
        )
        self.plane_normal = torch.stack(
            (
                (2 * pitch).sin() * (2 * roll).cos(),
                -(2 * roll).sin(),
                (2 * pitch).cos() * (2 * roll).cos(),
            ),
            dim=1,
        )
        if self.terrain is None:
            self._write("geom_quat", self._plane, self.plane_quat, env_mask)
        else:
            assert self.timing is not None
            self.terrain.apply(env_mask, self.plane_quat)
            self.timing.apply(w("loop_rate"))
        with self._warp_stream():
            # set_const allocates, so it cannot sit in a conditional CUDA graph (PARAM A100,
            # 2 Dec): recompute directly when any robot got a new world (one host check).
            if not self._can_skip_constants or bool(env_mask.any()):
                self._recompute_constants()

    def _recompute_constants(self) -> None:
        self.mjwarp.set_const(self.sim.wp_model, self.sim.wp_data, restore=True)

    def _capture_physics_tick(self) -> None:
        """Record one physics tick into the torch capture that is already open.

        Warp must be told about a capture it did not start (``external=True``): only then does
        it defer its memory frees until the capture ends. Unaware, it freed at once, which CUDA
        forbids during capture (Warp error 900 "operation not permitted when stream is
        capturing", vast RTX 5090, 2 Dec 2026). torch.cuda.graph captures in global mode.
        """
        torch_stream = torch.cuda.current_stream(self.device)
        stream = self.wp.stream_from_torch(torch_stream)
        # mjlab 1.5.3's cached TorchArray writes ctrl on the stream it saw outside capture.
        # Record those writes in order with the actuator computation and Warp physics kernels.
        ctrl = self.sim.data.ctrl
        previous_ctrl_stream = ctrl._torch_stream
        # One Warp stream object for the scope and the capture registration; no sync on
        # entry (a wait on uncaptured work would invalidate the capture).
        with self.wp.ScopedStream(stream, sync_enter=False):
            self.wp.capture_begin(
                stream=stream, external=True, capture_mode=self.wp.CaptureMode.GLOBAL
            )
            try:
                ctrl._torch_stream = torch_stream
                self._physics_tick()
            finally:
                ctrl._torch_stream = previous_ctrl_stream
                self.wp.capture_end(stream=stream)

    def _warp_stream(self) -> AbstractContextManager:
        if self.device.type == "cuda":
            return self.wp.ScopedStream(
                self.wp.stream_from_torch(torch.cuda.current_stream(self.device))
            )
        return self.wp.ScopedDevice(self.sim.wp_device)

    def _grip(self) -> None:
        w = self._world
        patch = (self.distance_m / w("patch_len_m")).long()
        signs = self.patch_signs[self.patch_slots, (patch - 1).clamp(0, 2)]
        scale = torch.where((patch > 0) & (patch <= w("patch_count")), signs * w("patch_depth"), 0)
        ratio = w("grip_split_ratio")[:, None]
        # Match deep.s4.worlds.sampler.split_grip's geometric mean.
        left_right = torch.where(self.left, ratio.rsqrt(), ratio.sqrt())
        mu = w("surf_mu")[:, None] * (1 + scale[:, None])
        if self.options.slip_friction_drop_max > 0.0 and self._reading is not None:
            wheel_speed_m_s = (
                self._reading.joint_velocities_rad_s[:, self._wheel_indices] * self.wheel_radius
            )
            body_speed_m_s = self._reading.base_linear_velocity_world_m_s[:, :2].norm(
                dim=1, keepdim=True
            )
            slip_ratio = (wheel_speed_m_s.abs() - body_speed_m_s).abs() / torch.maximum(
                wheel_speed_m_s.abs(), body_speed_m_s
            ).clamp_min(0.5)
            slip_scale = (
                1.0 - self.slip_drop_ratio * (1.0 - torch.exp(-slip_ratio / 0.15))
            ).clamp_min(0.35)
            slip_scale = torch.where(self.elapsed_s[:, None] > 0.0, slip_scale, 1.0)
            mu = mu * slip_scale
        friction = self.sim.model.geom_friction
        friction[:, self._wheel_geoms, 0] = mu * left_right
        friction[:, self._wheel_geoms, 2] = w("surf_c_r")[:, None] * self.wheel_radius

    def reset(self, env_mask: Tensor) -> None:
        """Reset the bool (num_envs,) mask to the stand keyframe with leg angle noise."""
        self.reset_mask.copy_(env_mask)
        with self._warp_stream():
            self.mjwarp.reset_data(self.sim.wp_model, self.sim.wp_data, reset=self._reset_mask_wp)
        pose = self._stand.expand(self.env_count, -1).clone()
        pose[:, :3] += self._stand[2] * (self.plane_normal - self._stand.new_tensor((0, 0, 1)))
        # The evaluator stand key has an identity orientation.
        pose[:, 3:7] = self.plane_quat
        if self.terrain is not None:
            deck_m = self.terrain.deck_heights_m[self.terrain.indices.long()]
            pose[:, :3] += deck_m[:, None] * self.plane_normal
        leg_ids = [self._qpos_ids[index] for index in self._legs]
        pose[:, leg_ids] += self.options.joint_reset_noise_rad * (
            2 * self._uniform((self.env_count, len(leg_ids))) - 1
        )
        data = self.sim.data
        data.qpos.copy_(torch.where(env_mask[:, None], pose, data.qpos))
        angles = 2 * torch.pi * self._uniform(self.push_start_s.shape)
        directions = torch.stack((angles.cos(), angles.sin()), 2)
        starts = 1 + (self.episode_length_s[:, None] - 2) * self._uniform(self.push_start_s.shape)
        starts[:, :_MAX_PUSHES].masked_fill_(
            self.push_slots >= self._world("push_count")[:, None], torch.inf
        )
        starts[:, -1] = torch.where(self._world("start") == 3, 0.1, torch.inf)
        directions[:, :-1] *= self._world("push_dv")[:, None, None]
        directions[:, -1] *= 2.2 * self._uniform((self.env_count, 1))
        self.push_start_s.copy_(torch.where(env_mask[:, None], starts, self.push_start_s))
        self.push_directions.copy_(
            torch.where(env_mask[:, None, None], directions, self.push_directions)
        )
        signs = torch.where(self._uniform(self.patch_signs.shape) < 0.5, -1.0, 1.0)
        self.patch_signs.copy_(torch.where(env_mask[:, None], signs, self.patch_signs))
        self.elapsed_s.masked_fill_(env_mask, 0)
        self.distance_m.masked_fill_(env_mask, 0)
        self._sample_extra_perturbations(env_mask)
        self.last_actions.masked_fill_(env_mask[:, None], 0)
        self.sensors.reset(env_mask, self.worlds)
        self._grip()
        if self.wheel_speed_caps is not None:
            self.wheel_speed_caps.reset(env_mask)
        self._set_motor_gains(env_mask)
        with self._warp_stream():
            if self.terrain is not None:
                self.terrain.refresh_spheres()
            self.mjwarp.kinematics(self.sim.wp_model, self.sim.wp_data)
        self.scene.update(0.0)
        self._reading = self._reset_reading(env_mask, pose)
        self._observation = None

    def _sample_extra_perturbations(self, env_mask: Tensor) -> None:
        if self.options.offcenter_push_share > 0.0:
            is_off = self._uniform(self.push_start_s.shape) < self.options.offcenter_push_share
            rx = (2.0 * self._uniform(self.push_start_s.shape) - 1.0) * 0.30
            rz = (2.0 * self._uniform(self.push_start_s.shape) - 1.0) * 0.08
            lever = torch.stack((rx, rz), dim=-1) * is_off[:, :, None]
            self.push_lever_m.copy_(torch.where(env_mask[:, None, None], lever, self.push_lever_m))
        if self.options.wind_max_m_s > 0.0:
            speed = self._uniform((self.env_count, 1)) * self.options.wind_max_m_s
            angle = self._uniform((self.env_count, 1)) * (2.0 * pi)
            wind = torch.cat((speed * angle.cos(), speed * angle.sin()), dim=1)
            self.wind_mean_m_s.copy_(torch.where(env_mask[:, None], wind, self.wind_mean_m_s))
            self.wind_gust_m_s.masked_fill_(env_mask[:, None], 0.0)
        if self.options.slip_friction_drop_max > 0.0:
            drop = self._uniform(self.slip_drop_ratio.shape) * self.options.slip_friction_drop_max
            self.slip_drop_ratio.copy_(torch.where(env_mask[:, None], drop, self.slip_drop_ratio))
        if self.options.thermal_derate_max > 0.0:
            thermal = self._uniform(self.thermal_drop.shape) * self.options.thermal_derate_max
            self.thermal_drop.copy_(torch.where(env_mask, thermal, self.thermal_drop))
        if (jitter := self.options.per_joint_motor_jitter) > 0.0:
            for scales in (
                self.per_joint_kp_scale,
                self.per_joint_kd_scale,
                self.per_joint_torque_scale,
            ):
                for scale in scales:
                    sampled = 1.0 + (2.0 * self._uniform(scale.shape) - 1.0) * jitter
                    scale.copy_(torch.where(env_mask[:, None], sampled, scale))

    def _set_motor_gains(self, mask: Tensor) -> None:
        use_jitter = self.options.per_joint_motor_jitter > 0.0
        for actuator, kp_scale, kd_scale in zip(
            self.robot.actuators, self.per_joint_kp_scale, self.per_joint_kd_scale, strict=True
        ):
            # Wheels have zero stiffness; their damping is the wheel servo gain.
            for parameter, column, jitter in (
                ("stiffness", "kp", kp_scale),
                ("damping", "kd", kd_scale),
            ):
                buffer = getattr(actuator, parameter)
                value = getattr(actuator.cfg, parameter) * self._world(column)[:, None]
                if use_jitter:
                    value = value * jitter
                buffer.copy_(torch.where(mask[:, None], value, buffer))
        previous = self._reading
        if previous is None:
            speed = torque = torch.zeros_like(self.last_actions)
        else:
            speed = previous.joint_velocities_rad_s.masked_fill(mask[:, None], 0)
            torque = previous.applied_torques_nm.masked_fill(mask[:, None], 0)
        self._motor_limits(torque, speed)

    def _motor_limits(self, torque_nm: Tensor, speed_rad_s: Tensor) -> None:
        w = self._world
        voltage = w("voltage")
        power_w = (torque_nm * speed_rad_s).clamp_min(0).sum(1)
        sag = 1 - power_w * w("battery_r") / (DRIVE_EFFICIENCY * (BUS_VOLTAGE_V * voltage).square())
        if self.options.thermal_derate_max > 0.0:
            sag = sag * (1.0 - self.thermal_drop * (self.elapsed_s / 60.0).clamp_max(1.0))
        sag = sag.clamp(0.5, 1.0)
        self.torque_scale[:, 0] = w("kt") * voltage * sag
        self.speed_scale[:, 0] = voltage * sag / w("kt")
        use_jitter = self.options.per_joint_motor_jitter > 0.0
        for actuator, torque_jitter in zip(
            self.robot.actuators, self.per_joint_torque_scale, strict=True
        ):
            cfg = actuator.cfg
            jitter_scale = torque_jitter if use_jitter else 1.0
            if hasattr(actuator, "curve_speed_scale"):
                actuator.curve_torque_scale.copy_(
                    self.torque_scale * cfg.curve_torque_multiplier * jitter_scale
                )
                actuator.curve_speed_scale.copy_(self.speed_scale * cfg.curve_speed_multiplier)
            else:
                actuator.force_limit.copy_(self.torque_scale * cfg.effort_limit * jitter_scale)
                actuator.saturation_effort.copy_(
                    self.torque_scale * cfg.saturation_effort * jitter_scale
                )
                if (
                    hasattr(actuator, "target_cap_rad_s")
                    and self.wheel_speed_caps is not None
                    and self.wheel_speed_caps.model == "dual_mix"
                ):
                    torch.mul(
                        self.speed_scale,
                        self.wheel_speed_caps.effective_no_load_rad_s(cfg.velocity_limit),
                        out=actuator.velocity_limit_motor,
                    )
                    if hasattr(actuator, "driving_cap_rad_s"):
                        actuator.driving_cap_rad_s.copy_(
                            self.wheel_speed_caps.effective_driving_cap_rad_s()
                        )
                elif hasattr(actuator, "target_cap_rad_s") and cfg.cap_model == "torque_line":
                    torch.mul(
                        self.speed_scale,
                        actuator.target_cap_rad_s,
                        out=actuator.velocity_limit_motor,
                    )
                else:
                    actuator.velocity_limit_motor.copy_(self.speed_scale * cfg.velocity_limit)
                    if hasattr(actuator, "driving_cap_rad_s"):
                        actuator.driving_cap_rad_s.copy_(actuator.target_cap_rad_s)

    @property
    def wheel_cap_rad_s(self) -> Tensor | None:
        """Return the live (robots, 4) target caps when the cap is enabled."""
        return None if self.wheel_speed_caps is None else self.wheel_speed_caps.applied_rad_s

    @property
    def wheel_cap_model(self) -> WheelSpeedCapModel:
        """Return the configured wheel law for torque and observation channels."""
        caps = self.wheel_speed_caps
        return caps.config.model if caps is not None else "clip"

    @property
    def wheel_cap_is_torque_line(self) -> Tensor | None:
        """Return per-robot bool mask when ``dual_mix`` wheel caps are active, else None."""
        caps = self.wheel_speed_caps
        if caps is not None and caps.model == "dual_mix":
            return caps.is_torque_line
        return None

    def _reset_reading(self, mask: Tensor, pose: Tensor) -> SimulatorReading:
        zeros = self.last_actions.new_zeros
        count = self.env_count
        joint_zeros = zeros((count, 16))
        lower, upper = joint_torque_limits_nm(
            joint_zeros,
            self.torque_scale,
            self.speed_scale,
            leg_actuator_law=self.config.leg_actuator_law,
            wheel_cap_rad_s=self.wheel_cap_rad_s,
            wheel_cap_model=self.wheel_cap_model,
        )
        calf_ground_m = (
            self.calf_terrain_height() if self._terrain_relative_calf_clearance else None
        )
        reset_reading = SimulatorReading(
            pose[:, 3:7],
            zeros((count, 3)),
            zeros((count, 3)),
            self._height(pose[:, :3]),
            pose[:, self._qpos_ids],
            joint_zeros,
            joint_zeros,
            lower,
            upper,
            zeros((count, 4)),
            zeros((count, 4)),
            zeros((count, 12)),
            torch.zeros_like(mask, dtype=torch.long),
            zeros((count,)),
            torch.full_like(self.elapsed_s, torch.inf),
            self.reader._fk_clearances_m(calf_terrain_height_m=calf_ground_m),
            wheel_speed_cap_rad_s=(
                self.wheel_cap_rad_s.detach().clone() if self.wheel_cap_rad_s is not None else None
            ),
        )
        if self._reading is None:
            return reset_reading
        values = {}
        for field in fields(SimulatorReading):
            if field.name == "deepak_mk9_geometry":
                continue
            new = getattr(reset_reading, field.name)
            keep = getattr(self._reading, field.name)
            if new is None or keep is None:
                values[field.name] = new if new is not None else keep
            else:
                values[field.name] = torch.where(
                    mask.reshape(-1, *([1] * (new.ndim - 1))), new, keep
                )
        return SimulatorReading(**values)

    def _height(self, positions_m: Tensor) -> Tensor:
        if self.terrain is not None:
            return positions_m[:, 2] - self._terrain_heights(positions_m)[:, 0]
        return (positions_m * self.plane_normal).sum(1) / self.plane_normal[:, 2]

    def _terrain_heights(self, base_m: Tensor) -> Tensor:
        wheels_m = self.sim.data.geom_xpos[:, self._wheel_geoms]
        positions_m = torch.cat((base_m[:, None], wheels_m), dim=1)
        with self._warp_stream():
            return self.terrain.heights(positions_m, self.plane_normal)

    def wheel_terrain_height(self, reading: SimulatorReading) -> Tensor:
        """Return ground elevation (robots, 4), in m at the current wheel x/y."""
        if self.terrain is not None:
            return self._terrain_heights(self.robot.data.root_link_pos_w)[:, 1:]
        heights_xy = self.sim.data.geom_xpos[:, self._wheel_geoms, :2]
        return -(heights_xy * self.plane_normal[:, None, :2]).sum(2) / self.plane_normal[:, 2:3]

    def calf_terrain_height(self) -> Tensor:
        """Return ground elevation (robots, 4), in m at each calf-link x/y."""
        calf_positions_m = self.robot.data.body_link_pos_w[:, self.reader.calf_body_indices]
        if self.terrain is not None:
            positions_m = torch.cat(
                (self.robot.data.root_link_pos_w[:, None], calf_positions_m), dim=1
            )
            with self._warp_stream():
                return self.terrain.heights(positions_m, self.plane_normal)[:, 1:]
        calf_xy = calf_positions_m[:, :, :2]
        return -(calf_xy * self.plane_normal[:, None, :2]).sum(2) / self.plane_normal[:, 2:3]

    def _apply_forces(self, velocity_m_s: Tensor) -> None:
        elapsed = self.elapsed_s[:, None]
        active = (self.push_start_s <= elapsed) & (elapsed < self.push_start_s + 0.1)
        push_force_n = (
            active[:, :, None] * self.push_directions * (self.total_mass_kg / 0.1)[:, None, None]
        )
        if self.options.wind_max_m_s > 0.0:
            period = self.policy_period_s
            alpha = (period / 3.0)[:, None] if isinstance(period, Tensor) else period / 3.0
            sigma_step = (2.0 * alpha) ** 0.5
            noise = torch.randn(
                self.wind_gust_m_s.shape, generator=self.generator, device=self.device
            )
            self.wind_gust_m_s.copy_((1.0 - alpha) * self.wind_gust_m_s + sigma_step * noise)
            relative_velocity = velocity_m_s.clone()
            relative_velocity[:, :2] -= self.wind_mean_m_s + self.wind_gust_m_s
            effective_cda = self._world("air_cda").clamp_min(0.09135)
            drag = -0.5 * 1.225 * effective_cda * relative_velocity.norm(dim=1)
        else:
            relative_velocity = velocity_m_s
            drag = -0.5 * 1.225 * self._world("air_cda") * velocity_m_s.norm(dim=1)
        wrench = self.sim.data.xfrc_applied[:, self._base]
        wrench[:, :3] = drag[:, None] * relative_velocity
        wrench[:, :2] += push_force_n.sum(1)
        kick_roll = 40.0 * ((self._world("start") == 2) & (self.elapsed_s < 0.1))
        if self.options.offcenter_push_share > 0.0:
            rx = self.push_lever_m[:, :, 0]
            rz = self.push_lever_m[:, :, 1]
            wrench[:, 3] = kick_roll - (rz * push_force_n[:, :, 1]).sum(1)
            wrench[:, 4] = (rz * push_force_n[:, :, 0]).sum(1)
            wrench[:, 5] = (rx * push_force_n[:, :, 1]).sum(1)
        else:
            wrench[:, 3] = kick_roll

    def _physics_tick(self) -> None:
        timing, terrain = self.timing, self.terrain
        steps = timing.max_steps if timing is not None else self.config.decimation
        for substep in range(steps):
            padded = timing is not None and substep >= timing.first_padding_step
            if padded:
                timing.save()
            if terrain is not None:
                terrain.refresh_spheres()
            self.scene.write_data_to_sim()
            self.mjwarp.step(self.sim.wp_model, self.sim.wp_data)
            if padded:
                timing.restore_padding(substep)
        if terrain is not None:
            terrain.refresh_spheres()
        self.mjwarp.forward(self.sim.wp_model, self.sim.wp_data)

    def _advance(self) -> None:
        if self.device.type != "cuda":
            with self._warp_stream():
                self._physics_tick()
            return
        if self._tick_graph is None or not self.options.use_tick_graph:
            # The first tick warms lazy kernels before any CUDA capture.
            with self._warp_stream():
                self._physics_tick()
            self._tick_graph = torch.cuda.CUDAGraph()
            return
        if self._tick_graph_instantiated:
            self._tick_graph.replay()
            return
        with torch.cuda.graph(self._tick_graph):
            self._capture_physics_tick()
        self._tick_graph_instantiated = True
        self._tick_graph.replay()

    def set_commands(self, command: Tensor, pose: Tensor) -> None:
        """Set the next frame's joystick (m/s, m/s, rad/s) and pose (m, rad, rad)."""
        self.command.copy_(command)
        self.pose.copy_(pose)
        self._observation = None

    def step(self, actions: Tensor) -> BackendStep:
        """Advance the batch by one policy tick and read contacts exactly once."""
        assert self._reading is not None
        reading = self._reading
        if self.config.calf_action_min is not None or self.config.calf_action_max is not None:
            actions = actions.clone()
            actions[:, [2, 6, 10, 14]] = actions[:, [2, 6, 10, 14]].clamp(
                min=self.config.calf_action_min,
                max=self.config.calf_action_max,
            )
        self.last_actions.copy_(actions)
        self._actions.process_action(self.sensors.action(actions))
        self._actions.apply_action()
        self._motor_limits(reading.applied_torques_nm, reading.joint_velocities_rad_s)
        self._apply_forces(reading.base_linear_velocity_world_m_s)
        self._advance()
        self.scene.update(self.config.policy_period_s)
        calf_ground_m = (
            self.calf_terrain_height()
            if self._terrain_relative_calf_clearance or self.reader.deepak_mk9
            else None
        )
        reading = self.reader.read(
            self.torque_scale,
            self.speed_scale,
            wheel_radius_m=self.wheel_radius,
            wheel_cap_rad_s=self.wheel_cap_rad_s,
            wheel_cap_model=self.wheel_cap_model,
            wheel_cap_is_torque_line=self.wheel_cap_is_torque_line,
            calf_terrain_height_m=calf_ground_m,
        )
        self._reading = replace(
            reading, base_height_m=self._height(self.robot.data.root_link_pos_w)
        )
        self.elapsed_s += self.policy_period_s
        self.distance_m += self.policy_period_s * reading.base_linear_velocity_world_m_s[
            :, :2
        ].norm(dim=1)
        self._grip()
        self._observation = None
        return BackendStep(
            self._reading, self._empty_frame, self._empty_frame, self._terminated(self._reading)
        )

    def _terminated(self, reading: SimulatorReading) -> Tensor:
        tilt_cos = 1 - 2 * reading.base_quaternion_wxyz[:, 1:3].square().sum(1)
        terminated = (
            (tilt_cos < self._fall_cos)
            | (reading.base_height_m < self.config.fall_height_m)
            | ((reading.self_contact_counts > 0) & self.config.is_self_contact_terminal)
            | ~torch.isfinite(reading.base_height_m)
        )
        if self.config.knee_floor_m is not None:
            terminated = terminated | (reading.fk_clearances_m[:, 0] < self.config.knee_floor_m)
        if self.config.ipsilateral_floor_m is not None:
            terminated = terminated | (
                reading.fk_clearances_m[:, 1] < self.config.ipsilateral_floor_m
            )
        if self.config.is_leg_floor_terminal:
            terminated = terminated | (reading.leg_floor_force_n > CONTACT_FORCE_THRESHOLD_N).any(
                dim=1
            )
        return terminated

    @property
    def reading(self) -> SimulatorReading:
        """Latest raw reading, with reset rows refreshed and no timing side effects."""
        assert self._reading is not None
        return self._reading

    def observe(self) -> BackendStep:
        """Build and cache the delivered S1 frame and matching S2 channels once per tick."""
        if self._observation is None:
            reading = self.reading
            self.clean_frame = self.sensors.clean_frame(
                reading, self._stance, self.command, self.pose, self.last_actions
            )
            frame = self.sensors.frame(self.clean_frame, reading.applied_torques_nm)
            channels = belief_channels(
                frame,
                include_commands=self.options.belief_include_commands,
                include_physics=self.options.belief_include_physics,
                calibration=self.options.physics_calibration,
                wheel_cap_rad_s=self.wheel_cap_rad_s,
                wheel_cap_model=self.wheel_cap_model,
            )
            self._observation = BackendStep(reading, frame, channels, self._terminated(reading))
        return self._observation
