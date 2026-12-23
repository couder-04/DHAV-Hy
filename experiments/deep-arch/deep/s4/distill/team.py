"""GPU-batched collector driver inputs and K2 actions for the team-teacher DAgger arm."""

import sys
from collections.abc import Mapping, Sequence
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor, nn

from deep.data.collection.damping_shim import WHEEL_SHIM_MODES, leg_target_shift
from deep.data.collection.sensor_wrapper import PolicyHistoryLayout
from deep.s1.frame_layout import BODY_RATE_SCALE, FRAME_SLICES, JOINT_SPEED_SCALE, WHEEL_JOINTS
from deep.s4.distill.per_robot_policy import PerRobotPolicy, usable_cpu_count
from deep.s4.distill.regime import RegimeName, RegimeTeacherRouter
from deep.s4.env.config import (
    HIP_ACTION_SCALE_RAD,
    THIGH_CALF_ACTION_SCALE_RAD,
    WHEEL_ACTION_SCALE_RAD_S,
    S4EnvConfig,
)
from deep.s4.env.robot_environment import RobotEnvironment
from deep.s4.training_only import mark_training_only
from deep.s4.worlds.planner import world_column

_OBSERVATION_TERMS = (
    "velocity_commands",
    "base_ang_vel",
    "projected_gravity",
    "joint_pos_rel",
    "joint_vel_rel",
    "last_action",
    "pose_commands",
)
_COMMAND_NAMES = ("lin_vel_x", "lin_vel_y", "ang_vel_z")


# Keep the gains, mask, and optional clip as explicit keyword-only parameters.
def rescale_wheel_velocity_targets(  # noqa: PLR0913
    teacher_targets_rad_s: Tensor,
    joint_speed_rad_s: Tensor,
    *,
    teacher_wheel_kd_nm_s_rad: Tensor | float,
    official_wheel_kd_nm_s_rad: float,
    wheel_mask: Tensor,
    wheel_clip_rad_s: float | None = None,
) -> Tensor:
    """Rescale wheel velocity targets from teacher kd to official kd for torque parity.

    Applies ``w*_off = dq + (kd_w_teacher / kd_w_official) * (w*_teacher - dq)`` on
    ``wheel_mask`` joints and clips wheel targets to ``[-wheel_clip_rad_s, +wheel_clip_rad_s]``
    when ``wheel_clip_rad_s`` is given. Leg slots are left unchanged.
    """
    if official_wheel_kd_nm_s_rad <= 0.0:
        raise ValueError("official_wheel_kd_nm_s_rad must be positive")
    if wheel_clip_rad_s is not None and wheel_clip_rad_s <= 0.0:
        raise ValueError("wheel_clip_rad_s must be positive when provided")
    mask = wheel_mask.to(device=teacher_targets_rad_s.device, dtype=torch.bool)
    teacher_kd = torch.as_tensor(
        teacher_wheel_kd_nm_s_rad,
        device=teacher_targets_rad_s.device,
        dtype=teacher_targets_rad_s.dtype,
    )
    if bool((torch.where(mask, teacher_kd, 1.0) <= 0.0).any()):
        raise ValueError("teacher_wheel_kd_nm_s_rad must be positive on wheel joints")
    ratio = teacher_kd / official_wheel_kd_nm_s_rad
    rescaled = joint_speed_rad_s + ratio * (teacher_targets_rad_s - joint_speed_rad_s)
    if wheel_clip_rad_s is not None:
        rescaled = rescaled.clamp(-wheel_clip_rad_s, wheel_clip_rad_s)
    return torch.where(mask, rescaled, teacher_targets_rad_s)


class TeamTeacher(nn.Module):
    """Read one submission's deploy metadata and run its frozen TorchScript in a batch."""

    def __init__(
        self,
        settings: dict,
        robot: S4EnvConfig,
        count: int,
        device: torch.device,
        *,
        worker_count: int = 1,
    ) -> None:
        super().__init__()
        mark_training_only(self)
        self.name = settings["name"]
        self.wheel_shim = settings["wheel_shim"]
        if self.wheel_shim not in WHEEL_SHIM_MODES:
            raise ValueError(f"{self.name}: invalid wheel shim {self.wheel_shim!r}")
        sys.path.insert(0, str(settings["scripts_dir"]))
        try:
            evaluator = import_module("eval_policy_dhav1w")
            driver = import_module("sim2sim_mujoco_dhav1w")
            runtime = evaluator.build_runtime(
                self.name,
                str(settings["policy_path"]),
                str(settings["deploy_path"]),
                False,
                actuator_args=SimpleNamespace(actuator_model="auto"),
            )
        finally:
            sys.path.pop(0)
        if runtime.kind != "jit":
            raise ValueError(f"{self.name} requires a TorchScript policy artifact")
        if runtime.policy_dt != robot.policy_period_s:
            raise ValueError(f"{self.name} policy period differs from S4")
        # Batch-1 stateful TorchScript: one CPU copy per robot (per_robot_policy.py).
        self.policy = PerRobotPolicy(
            runtime.policy,
            count,
            output_width=16,
            input_width=runtime.num_obs_history,
            worker_count=worker_count,
        )
        self.layout = PolicyHistoryLayout(
            history_ticks=runtime.num_obs_history // runtime.num_one_step_obs,
            frame_width=runtime.num_one_step_obs,
            has_pose_command=runtime.has_pose_cmd,
            is_term_major=runtime.history_layout == driver.LAYOUT_TERM_MAJOR,
        )
        widths = [width for _, width in self.layout.blocks()]
        self.history = torch.zeros(
            count, self.layout.history_ticks, self.layout.frame_width, device=device
        )
        self.raw_clip = runtime.raw_action_clip
        self.term_clips = [
            runtime.term_clips.get(term) for term in _OBSERVATION_TERMS[: len(widths)]
        ]
        self.widths = widths
        self.term_scales = (1, runtime.ang_vel_scale, 1, 1, runtime.joint_vel_scale, 1, 1)

        def tensor(
            value: np.ndarray | Sequence[float] | Sequence[tuple[float, float]],
            dtype: torch.dtype = torch.float32,
        ) -> Tensor:
            return torch.as_tensor(value, device=device, dtype=dtype)

        self.joints = tensor(runtime.action_to_joint, torch.long)
        self.policy_to_joint = self.joints.argsort()
        if sorted(runtime.action_to_joint.tolist()) != list(range(16)):
            raise ValueError(f"{self.name} must emit a permutation of the 16 S4 joints")
        self.jvel_permutation = (
            tensor(runtime.legacy_jvel_perm, torch.long)
            if runtime.legacy_jvel_perm is not None
            else None
        )
        self.wheels = tensor([slot in WHEEL_JOINTS for slot in range(16)], torch.bool)
        self.scale = tensor(runtime.per_joint_scale)
        if (self.scale == 0).any():
            raise ValueError(f"{self.name} has a zero action scale")
        self.plant_scale = tensor(
            [
                HIP_ACTION_SCALE_RAD,
                THIGH_CALF_ACTION_SCALE_RAD,
                THIGH_CALF_ACTION_SCALE_RAD,
                WHEEL_ACTION_SCALE_RAD_S,
            ]
            * 4
        )
        self.stance = tensor(robot.default_joint_positions_rad).masked_fill(self.wheels, 0)
        self.offset = tensor(runtime.default_joint_pos).masked_fill(self.wheels, 0) - self.stance
        self.driver_kd = tensor(runtime.kd)
        self.official_wheel_kd = robot.wheel_damping_nm_s_rad
        self.wheel_clip_rad_s = robot.wheel_target_clip_rad_s if robot.clip_wheel_targets else None
        self.target_lower, self.target_upper = tensor(runtime.target_lo), tensor(runtime.target_hi)
        self.wheel_ratio = torch.where(
            self.wheels & (self.wheel_shim == "velocity_ratio"),
            self.driver_kd / self.official_wheel_kd,
            1,
        )
        if (self.wheel_ratio <= 0).any():
            raise ValueError(f"{self.name} wheel velocity shim requires positive wheel gains")
        self.plant_kp, self.plant_kd = robot.leg_stiffness_nm_rad, robot.leg_damping_nm_s_rad
        deploy = driver._resolve_deploy_cfg(
            str(settings["policy_path"]), str(settings["deploy_path"])
        )
        command_ranges = deploy.get("twist_command", {})
        self.command_low, self.command_high = tensor(
            [command_ranges.get(name, (-9, 9)) for name in _COMMAND_NAMES]
        ).unbind(dim=1)

    # Keep the batched observation inputs as separate tensors.
    def forward(  # noqa: PLR0913, PLR0917
        self,
        frame: Tensor,
        joint_speed_rad_s: Tensor,
        previous_speed_rad_s: Tensor,
        previous_actions: Tensor,
        worlds: Tensor,
        starts: Tensor,
        active: Tensor,
    ) -> Tensor:
        """Map the delivered S1 frame (robots, 60) to K2-corrected S4 action units.

        Only bool (robots,) ``active`` rows run the policy (their rows of other teachers are
        not used); the rest return the targets of a zero policy action.
        """
        self.submit(
            frame, joint_speed_rad_s, previous_speed_rad_s, previous_actions, worlds, starts, active
        )
        return self.collect()

    def submit(  # noqa: PLR0913, PLR0917
        self,
        frame: Tensor,
        joint_speed_rad_s: Tensor,
        previous_speed_rad_s: Tensor,
        previous_actions: Tensor,
        worlds: Tensor,
        starts: Tensor,
        active: Tensor,
    ) -> None:
        """Build this tick's teacher inputs and hand them to the CPU workers (see forward).

        Splitting submit and collect lets both teachers' workers run at the same time.
        """
        kp = self.plant_kp * world_column(worlds, "kp")[:, None]
        kd_scale = world_column(worlds, "kd")[:, None]
        gap = (self.plant_kd - self.driver_kd) * kd_scale
        shift = leg_target_shift(gap, joint_speed_rad_s, kp).masked_fill(self.wheels, 0)
        previous_shift = leg_target_shift(gap, previous_speed_rad_s, kp).masked_fill(self.wheels, 0)
        wheel_gap = 1 - self.wheel_ratio
        previous_targets = (
            previous_actions * self.plant_scale
            - self.offset
            - previous_shift
            - wheel_gap * previous_speed_rad_s
        ) / self.wheel_ratio
        last_action = (previous_targets / self.scale).index_select(1, self.joints)
        if self.raw_clip is not None:
            last_action = last_action.clamp(-self.raw_clip, self.raw_clip)
        last_action = last_action.masked_fill(starts[:, None], 0)
        joint_speed = frame[:, FRAME_SLICES["joint_speeds"]]
        if self.jvel_permutation is not None:
            joint_speed = joint_speed.index_select(1, self.jvel_permutation)
        parts = (
            frame[:, FRAME_SLICES["command"]].clamp(self.command_low, self.command_high),
            frame[:, FRAME_SLICES["body_rate"]] / BODY_RATE_SCALE,
            frame[:, FRAME_SLICES["gravity_body_frame"]],
            frame[:, FRAME_SLICES["joint_positions"]] - self.offset,
            joint_speed / JOINT_SPEED_SCALE,
            last_action,
            frame[:, FRAME_SLICES["pose_command"]],
        )
        teacher_frame = torch.cat(
            [
                (part if clip is None else part.clamp(*clip)) * scale
                for part, clip, scale in zip(parts, self.term_clips, self.term_scales, strict=False)
            ],
            dim=1,
        )
        advanced = torch.cat((self.history[:, 1:], teacher_frame[:, None]), dim=1)
        self.history = torch.where(starts[:, None, None], teacher_frame[:, None], advanced)
        if self.layout.is_term_major:
            inputs = torch.cat(
                [block.flatten(1) for block in self.history.split(self.widths, dim=2)], dim=1
            )
        else:
            inputs = self.history.flip((1,)).flatten(1)
        self.policy.reset(starts)
        self.policy.submit(inputs, active)
        self.pending = (shift, joint_speed_rad_s, wheel_gap, inputs.shape[0])

    def collect(self) -> Tensor:
        """Return the submitted tick's (robots, 16) targets in S4 action units."""
        shift, joint_speed_rad_s, _wheel_gap, robot_count = self.pending
        actions = self.policy.collect()
        if actions.shape != (robot_count, 16):
            raise ValueError(f"{self.name} policy must return one 16-vector per robot")
        if self.raw_clip is not None:
            actions = actions.clamp(-self.raw_clip, self.raw_clip)
        targets = self.scale * actions.index_select(1, self.policy_to_joint)
        targets = (targets + self.stance + self.offset).clamp(self.target_lower, self.target_upper)
        if self.wheel_shim == "velocity_ratio":
            targets = rescale_wheel_velocity_targets(
                targets,
                joint_speed_rad_s,
                teacher_wheel_kd_nm_s_rad=self.driver_kd,
                official_wheel_kd_nm_s_rad=self.official_wheel_kd,
                wheel_mask=self.wheels,
                wheel_clip_rad_s=self.wheel_clip_rad_s,
            )
        targets = targets + shift
        return (targets - self.stance) / self.plant_scale


class TeamTeachers(nn.Module):
    """Label DAgger states with a seeded per-episode or command-range teacher choice."""

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        settings: tuple[dict, ...],
        selection: str | None,
        environment: RobotEnvironment,
        robot: S4EnvConfig,
        bounds: Tensor,
        seed: int,
        *,
        labelled_robot_count: int | None = None,
        regime_router: RegimeTeacherRouter | None = None,
        regime_to_teacher: Mapping[RegimeName, str] | None = None,
    ) -> None:
        super().__init__()
        mark_training_only(self)
        self.selection, self.environment = selection, environment
        self.bounds = bounds
        self.regime_router = regime_router
        self.regime_to_teacher = regime_to_teacher
        env_count = environment.parts.backend.env_count
        count = env_count if labelled_robot_count is None else min(labelled_robot_count, env_count)
        # Split the CPUs between the teachers' worker processes, two kept for the trainer.
        workers = max(1, (usable_cpu_count() - 2) // len(settings))
        scenarios = [
            TeamTeacher(item, robot, count, bounds.device, worker_count=workers)
            for item in settings
        ]
        self.teachers = nn.ModuleList(scenarios)
        self.low = torch.stack([teacher.command_low[0] for teacher in self.teachers])
        self.high = torch.stack([teacher.command_high[0] for teacher in self.teachers])
        self.rows = torch.arange(count, device=bounds.device)
        self.selected = torch.zeros_like(self.rows)
        self.previous_speed = bounds.new_zeros((len(self.rows), 16))
        self.generator = torch.Generator(device=bounds.device).manual_seed(seed)

    def _collect_selected_actions(self, actor_observations: Tensor) -> Tensor:
        """Step teachers and return raw (robots, 16) selected targets in S4 action units."""
        env = self.environment
        count = len(self.rows)
        backend, starts = env.parts.backend, env.last_reset_mask[:count]
        frame = actor_observations[:, :60]
        speed = backend.reading.joint_velocities_rad_s[:count]
        self._select(frame, starts, backend.worlds[:count])
        for index, teacher in enumerate(self.teachers):
            teacher.submit(
                frame,
                speed,
                self.previous_speed,
                backend.last_actions[:count],
                backend.worlds[:count],
                starts,
                self._active(index),
            )
        labels = torch.stack([teacher.collect() for teacher in self.teachers], dim=1)
        self.previous_speed.copy_(speed)
        return labels[self.rows, self.selected]

    def dagger_actions(self, actor_observations: Tensor) -> Tensor:
        """Return (robots, 16) bounded action targets in [-B, B] without atanh."""
        return self._collect_selected_actions(actor_observations).clamp(-self.bounds, self.bounds)

    def dagger_means(self, actor_observations: Tensor) -> Tensor:
        """Return (robots, 16) bounded-action targets in the student's pre-squash units.

        ``actor_observations`` holds the labelled (leading) robots only.
        """
        corrected = self._collect_selected_actions(actor_observations) / self.bounds
        return corrected.clamp(-1 + 1e-6, 1 - 1e-6).atanh()

    def _select(self, frame: Tensor, starts: Tensor, worlds: Tensor) -> None:
        """Pick each robot's teacher: regime router, nearest command range, or per-episode draw."""
        if self.selection == "regime":
            if self.regime_router is None:
                raise ValueError("selection='regime' requires a RegimeTeacherRouter")
            slope_deg = torch.hypot(
                world_column(worlds, "slope_deg"), world_column(worlds, "side_deg")
            )
            is_stair = (world_column(worlds, "step_m") > 0.0) & (
                world_column(worlds, "step_count") > 0.0
            )
            payload_kg = world_column(worlds, "payload_kg")
            grip = world_column(worlds, "mu")
            self.selected = self.regime_router.route_teacher_indices(
                [teacher.name for teacher in self.teachers],
                regime_to_teacher=self.regime_to_teacher,
                vx_cmd=frame[:, 0],
                vy_cmd=frame[:, 1],
                wz_cmd=frame[:, 2],
                slope_deg=slope_deg,
                is_stair=is_stair,
                payload_kg=payload_kg,
                grip=grip,
            )
            return
        if self.selection == "speed_range":
            command = frame[:, :1]
            distance = (self.low - command).clamp_min(0) + (command - self.high).clamp_min(0)
            self.selected = distance.argmin(dim=1)
            return
        drawn = torch.randint(
            len(self.teachers),
            self.selected.shape,
            device=self.selected.device,
            generator=self.generator,
        )
        self.selected = torch.where(starts, drawn, self.selected)

    def _active(self, index: int) -> Tensor:
        """Return the robots whose teacher ``index`` must advance this tick.

        Per episode only the drawn teacher runs (its state then follows the whole episode);
        ``speed_range`` and ``regime`` can switch teachers at any tick, so every teacher runs
        for every robot to keep internal buffers and state fresh.
        """
        if self.selection in ("speed_range", "regime"):
            return torch.ones_like(self.selected, dtype=torch.bool)
        return self.selected == index
