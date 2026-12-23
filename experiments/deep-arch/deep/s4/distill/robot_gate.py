"""Paired rollouts of the DAgger student and teacher on fixed simulator cases."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from deep.s4.commands.bands import SPEED_BAND_NAMES, speed_band_index
from deep.s4.distill.config import DaggerGateConfig
from deep.s4.distill.dagger import DaggerTrainer
from deep.s4.distill.gate_metrics import GateTick, RolloutMetrics, failed_metrics
from deep.s4.env.robot_environment import RobotEnvironment
from deep.s4.worlds.planner import world_column

TERRAIN_GROUPS = ("flat", "slope", "rough", "obstacles", "stairs", "drop")


def _terrain_groups(worlds: Tensor, *, has_geometry: bool) -> Tensor:
    """Group nominal terrain by its dominant configured geometry."""
    slope = (world_column(worlds, "slope_deg") != 0) | (world_column(worlds, "side_deg") != 0)
    groups = slope.long()
    if has_geometry:
        rough = (world_column(worlds, "bump_m") > 0) | (world_column(worlds, "smooth_noise_m") > 0)
        obstacles = (world_column(worlds, "obstacle_count") > 0) & (
            world_column(worlds, "obstacle_m") > 0
        )
        stairs = (world_column(worlds, "step_count") > 0) & (world_column(worlds, "step_m") > 0)
        drop = world_column(worlds, "drop_on") > 0.5
        for index, mask in enumerate((rough, obstacles, stairs, drop), start=2):
            groups.masked_fill_(mask, index)
    return groups


@dataclass(frozen=True)
class GateRollout:
    """Evaluation metrics along with the matched initial cases."""

    metrics: RolloutMetrics
    worlds: Tensor
    commands: Tensor


class RobotDaggerGate:
    """Reuse the simulator batch with separate RNG streams and fixed first episodes."""

    def __init__(
        self, environment: RobotEnvironment, trainer: DaggerTrainer, config: DaggerGateConfig
    ) -> None:
        self.environment = environment
        self.trainer = trainer
        self.config = config
        self.labelled = trainer.labelled_count()
        self.leg_hit_index = environment.term_names.index("C2_leg_hit")
        parts = environment.parts
        objects = (
            environment,
            parts.planner,
            parts.command_sampler,
            parts.backend,
            getattr(parts.backend, "sensors", None),
            getattr(parts.backend, "wheel_speed_caps", None),
            trainer.parts.teacher,
        )
        self.generators = [
            generator
            for owner in objects
            if isinstance(generator := getattr(owner, "generator", None), torch.Generator)
        ]

    @contextmanager
    def _evaluation_stream(self) -> Iterator[None]:
        states = [generator.get_state() for generator in self.generators]
        try:
            for index, generator in enumerate(self.generators):
                generator.manual_seed(self.config.evaluation_seed + index)
            # The teacher velocity shim uses this history on the first tick.
            previous_speed = getattr(self.trainer.parts.teacher, "previous_speed", None)
            if isinstance(previous_speed, Tensor):
                previous_speed.zero_()
            yield
        finally:
            for generator, state in zip(self.generators, states, strict=True):
                generator.set_state(state)

    @torch.no_grad()
    def evaluate(self) -> dict:
        """Compare the teacher and current student, each driving its own matched rollout."""
        with self._evaluation_stream():
            teacher = self._rollout(teacher_drives=True)
        with self._evaluation_stream():
            student = self._rollout(teacher_drives=False)
        if not torch.equal(student.worlds, teacher.worlds) or not torch.equal(
            student.commands, teacher.commands
        ):
            raise RuntimeError("DAgger gate teacher and student received different cases")
        return self._report(student, teacher)

    def reset_training(self) -> None:
        """Start fresh training episodes after the gate used the simulator batch."""
        observations = self.environment.reset()
        self.trainer.actor_observations, self.trainer.critic_observations = observations
        previous_speed = getattr(self.trainer.parts.teacher, "previous_speed", None)
        if isinstance(previous_speed, Tensor):
            previous_speed.zero_()

    def _rollout(self, *, teacher_drives: bool) -> GateRollout:
        env = self.environment
        actor_obs, critic_obs = env.reset(hold_commands=True)
        assert env.plan is not None and env.commands is not None
        worlds = env.plan.world_values[: self.labelled].clone()
        commands = env.commands.velocity_commands[: self.labelled].clone()
        raw_speed = commands[:, 0]
        metrics = RolloutMetrics(raw_speed)
        actor = self.trainer.parts.student
        for _ in range(self.config.evaluation_ticks):
            teacher_actions = self.trainer.deterministic_teacher_actions(actor_obs, critic_obs)
            actions = actor(actor_obs).deterministic_actions()
            actions[self.labelled :] = 0.0
            imitation_error = None
            if teacher_drives:
                actions[: self.labelled] = teacher_actions
            else:
                imitation_error = (actions[: self.labelled] - teacher_actions).square().mean(1)
            finite = torch.isfinite(actions)
            actions = actions.masked_fill(~finite, 0.0)
            step = env.step(actions, torch.zeros_like(actions))
            actor_obs, critic_obs = step.actor_observations, step.critic_observations
            achieved = env.last_achieved_vx_m_s
            assert achieved is not None
            rows = slice(self.labelled)
            metrics.add_tick(
                GateTick(
                    falls=env.last_measured_fall_mask[rows],
                    self_contacts=env.last_measured_self_contact_mask[rows],
                    leg_hits=step.term_values[rows, self.leg_hit_index] > 0,
                    tracking_error_m_s=(achieved[rows] - raw_speed).abs(),
                    invalid=env.last_nonfinite_mask[rows] | ~finite[rows].all(1),
                    done=step.dones[rows],
                    imitation_error=imitation_error,
                )
            )
        return GateRollout(metrics, worlds, commands)

    def _report(self, student: GateRollout, teacher: GateRollout) -> dict:
        has_geometry = getattr(self.environment.parts.planner, "terrain_geometry", False)
        terrain = _terrain_groups(student.worlds, has_geometry=has_geometry)
        speed_band = speed_band_index(student.commands[:, 0])
        masks = {"overall": torch.ones_like(speed_band, dtype=torch.bool)}
        for terrain_id, name in enumerate(TERRAIN_GROUPS):
            for band_id, band in enumerate(SPEED_BAND_NAMES):
                masks[f"{name}/{band}"] = (terrain == terrain_id) & (speed_band == band_id)

        slices, empty = {}, []
        for name, rows in masks.items():
            if not bool(rows.any()):
                empty.append(name)
                continue
            candidate = student.metrics.slice(rows)
            reference = teacher.metrics.slice(rows)
            slices[name] = {
                "student": asdict(candidate)
                | {"mean_episode_length_ticks": candidate.episode_length_ticks},
                "teacher": asdict(reference)
                | {"mean_episode_length_ticks": reference.episode_length_ticks},
                "failed_metrics": failed_metrics(candidate, reference, self.config),
            }
        imitation_ticks = int(student.metrics.imitation_ticks.sum())
        return {
            "slices": slices,
            "empty_slices": empty,
            "behavior_passed": all(not row["failed_metrics"] for row in slices.values()),
            "imitation_ticks": imitation_ticks,
            "imitation_mse": (
                float(student.metrics.imitation_squared_error.sum()) / imitation_ticks
                if imitation_ticks
                else None
            ),
        }
