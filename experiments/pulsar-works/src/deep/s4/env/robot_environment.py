"""S4 robot environment: one PPO tick over a simulator backend (orchestration, any device).

`RobotEnvironment` implements the PPO runner's `TrainingEnvironment`. It owns what happens
between simulator steps: episode resets with new worlds and lengths (D101), joystick command
draws and resampling (D77), the heading driver (R7), the S2 belief stage, the S3 limiter (its
contract goes into the actor input, its governed command u is what the robot is scored
against), the step state and the reward / cost terms. The simulator itself is behind
`SimulatorBackend`; the mjlab backend (GPU) implements it with `MjlabReader`, the S1 frame and
the world application, and is not part of this module.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor, nn

from deep.s3.limiter.belief_layout import GAUSS_HEAD_COUNT
from deep.s3.limiter.contract import S3_OUTPUT_SLICES
from deep.s4.commands.bands import SPEED_BAND_COUNT
from deep.s4.commands.region import CommandRamp
from deep.s4.commands.sampler import CommandDraw, JoystickCommandSampler, heading_driver_turn_rate
from deep.s4.constraints.base import ConstraintMethod
from deep.s4.costs.config import FALL_HEIGHT_M, FALL_TILT_RAD
from deep.s4.env.state_builder import S4StateBuilder, SimulatorReading, TickContext, yaw_rad
from deep.s4.observations.layout import ActorObservationLayout, assemble_actor_observations
from deep.s4.observations.privileged import assemble_critic_observations
from deep.s4.ppo.environment import EnvironmentStep
from deep.s4.rewards.extra_deepak_mk9 import DEEPAK_MK9_TERM_NAME
from deep.s4.state import S4StepState
from deep.s4.terms import TermSpec, evaluate_terms, reward_mask, term_names

COMMAND_SLOT = slice(*S3_OUTPUT_SLICES["command_u"])
RAMP_TOLERANCE = 1e-3  # m/s or rad/s: the governed command still moving toward the stick


@dataclass(frozen=True)
class BackendStep:
    """What the simulator reports for every environment at one policy tick.

    Attributes
    ----------
    reading : SimulatorReading
        Raw state for the step state (`deep.s4.env.state_builder`).
    frame : Tensor
        float32 (num_envs, 60) evaluator frame (`deep.s1.frame_layout` order).
    belief_channels : Tensor
        float32 (num_envs, channel_count) S1 channels the streaming S2 network reads.
    is_terminated : Tensor
        bool (num_envs,): fall or other termination this tick (not time-outs).
    """

    reading: SimulatorReading
    frame: Tensor
    belief_channels: Tensor
    is_terminated: Tensor


class SimulatorBackend(Protocol):
    """A batch of simulated robots stepped at the policy rate (mjlab on a GPU, or a fake)."""

    env_count: int

    def apply_worlds(self, env_mask: Tensor, world_values: Tensor) -> None:
        """Set the world (S0 columns, float (masked count, world_size)) of masked robots."""
        ...

    def reset(self, env_mask: Tensor) -> None:
        """Put the masked robots back at their start pose in their current world."""
        ...

    def step(self, actions: Tensor) -> BackendStep:
        """Apply float32 (num_envs, 16) actions for one policy tick and report."""
        ...

    def observe(self) -> BackendStep:
        """Report the current state without stepping (after resets)."""
        ...


@dataclass(frozen=True)
class EpisodePlan:
    """New episodes for ``count`` robots: world, length and the values the terms need.

    Attributes
    ----------
    world_values : Tensor
        float32 (count, world_size), S0 world columns (also the critic's world input).
    episode_length_s, max_speed_m_s, total_mass_kg : Tensor
        float32 (count,): episode length (s, D101), v_max(w) (m/s), robot + payload (kg).
    """

    world_values: Tensor
    episode_length_s: Tensor
    max_speed_m_s: Tensor
    total_mass_kg: Tensor
    terrain_indices: Tensor | None = None
    is_full_pool: Tensor | None = None


EpisodePlanner = Callable[[int], EpisodePlan]


@dataclass(frozen=True)
class RobotEnvironmentConfig:
    """Settings the design leaves open: all required.

    Attributes
    ----------
    region_top_m_s : float
        Current top of the growing command region (m/s, `deep.s4.commands.region`).
    heading_gain_per_s : float
        R7 heading driver gain (1/s) for robots that use it.
    governor_rate_deadband_m_s2 : float or None
        D109 Q26: C7's launch / brake phase is while the governor's |du_x/dt| is above this
        deadband (m/s2). None keeps the older rule (stick and governed u still apart). The
        value is open in the design.
    is_s3_off : bool
        User order 4 Dec 2026 (S3 removal arm): the robot is commanded, rewarded and scored on
        the raw stick command, and the 37 S3 contract inputs are fed as zeros so the actor
        input size and existing checkpoints stay valid. False keeps the S3 limiter.
    """

    region_top_m_s: float
    heading_gain_per_s: float
    governor_rate_deadband_m_s2: float | None = None
    max_abs_term_value: float | None = None
    actor_observation_clip: float | None = None
    is_s3_off: bool = False

    def __post_init__(self) -> None:
        """Validate optional term and observation magnitude guards."""
        limit = self.max_abs_term_value
        if limit is not None and (not math.isfinite(limit) or limit <= 0.0):
            raise ValueError("max_abs_term_value must be finite and positive")
        obs_clip = self.actor_observation_clip
        if obs_clip is not None and (not math.isfinite(obs_clip) or obs_clip <= 0.0):
            raise ValueError("actor_observation_clip must be finite and positive")


@dataclass(frozen=True)
class RobotEnvironmentParts:
    """The pieces the environment wires together (built by `deep.s4.wiring`)."""

    backend: SimulatorBackend
    planner: EpisodePlanner
    command_sampler: JoystickCommandSampler
    belief_stage: nn.Module
    belief_view: nn.Module | None
    limiter: nn.Module | None
    terms: tuple[TermSpec, ...]
    builder: S4StateBuilder
    layout: ActorObservationLayout
    policy_period_s: float
    # D109 Q34: terrain height under each wheel (m) appended to the critic input; None = off.
    wheel_terrain_height: Callable[[SimulatorReading], Tensor] | None = None
    device: str = "cpu"
    fixed_batch: bool = False
    constraint: ConstraintMethod | None = None
    seed: int = 0


class RobotEnvironment:
    """The mjlab robot training environment behind the PPO runner (see module docstring)."""

    def __init__(self, parts: RobotEnvironmentParts, config: RobotEnvironmentConfig) -> None:
        if not config.is_s3_off and (parts.limiter is None or parts.belief_view is None):
            raise ValueError("limiter and belief_view are required when is_s3_off is False")
        self.parts, self.config = parts, config
        self.term_names = term_names(parts.terms)
        self.reward_term_count = int(reward_mask(parts.terms).sum())
        self.actor_observation_size = parts.layout.size
        count, device = parts.backend.env_count, parts.device
        self.generator = torch.Generator(device=device).manual_seed(parts.seed)
        self.last_reset_mask = torch.ones(count, dtype=torch.bool, device=device)
        self.last_nonfinite_mask = torch.zeros(count, dtype=torch.bool, device=device)
        self.last_measured_fall_mask = torch.zeros_like(self.last_nonfinite_mask)
        self.last_measured_self_contact_mask = torch.zeros_like(self.last_nonfinite_mask)
        self.last_metrics: Tensor | None = None
        self.last_deepak_mk9_terms: tuple[tuple[str, ...], Tensor] | None = None
        self.last_curriculum_metrics: Tensor | None = None
        self.last_curriculum_mask: Tensor | None = None
        self.last_achieved_vx_m_s: Tensor | None = None
        self.last_raw_stick_vx_m_s: Tensor | None = None
        self.last_speed_band_index: Tensor | None = None
        self.last_base_height_m: Tensor | None = None
        self.last_contact_mask: Tensor | None = None
        self.full_pool_includes_full_speed = False
        if parts.fixed_batch:
            self.reset_builder = S4StateBuilder(
                count,
                parts.policy_period_s,
                parts.builder.overloads.overload_fraction,
                device=device,
            )
        self.command_left_s = torch.zeros(count, device=device)
        self.episode_ticks = torch.zeros(count, dtype=torch.int64, device=device)
        self.heading_target_rad = torch.zeros(count, device=device)
        self.governed_command = torch.zeros(count, 3, device=device)
        self.previous_governed_command = torch.zeros(count, 3, device=device)
        self.actions = torch.zeros(count, 16, device=device)
        self.commands: CommandDraw | None = None
        command_config = getattr(parts.command_sampler, "config", None)
        self.command_ramp = (
            CommandRamp(count, command_config.ramp_rate_m_s2, device=device)
            if command_config is not None and command_config.is_ramp_enabled
            else None
        )
        self._is_stick_ramping = torch.zeros(count, dtype=torch.bool, device=device)
        # Command top; a training curriculum lowers it below the config value and grows it.
        self.region_top_m_s = config.region_top_m_s
        self.plan: EpisodePlan | None = None
        self.critic_observation_size = -1  # known after the first reset (world size)

    def reset(self, *, hold_commands: bool = False) -> tuple[Tensor, Tensor]:
        """Reset every robot; return (actor_observations, critic_observations)."""
        everyone = torch.ones_like(self.episode_ticks, dtype=torch.bool)
        self.last_reset_mask = everyone
        self._reset_envs(everyone)
        if hold_commands:
            assert self.commands is not None
            self.command_left_s.fill_(torch.inf)
            self.commands.uses_heading_driver.zero_()
        self._step_command_ramp()
        observation = self._observe()
        state = self.parts.builder.build(observation.reading, self._context(observation))
        self.parts.builder.reset(everyone)  # tick 0 must not count as history
        actor, critic = self._observations(observation, state)
        self.critic_observation_size = critic.shape[1]
        return actor, critic

    def step(self, actions: Tensor, action_std: Tensor) -> EnvironmentStep:
        """Advance one policy tick and return observations, term values and episode ends."""
        stepped = self.parts.backend.step(actions)
        self.actions = actions.clone()
        state = self.parts.builder.build(stepped.reading, self._context(stepped, action_std))
        components: dict[str, tuple[tuple[str, ...], Tensor]] = {}
        term_values = evaluate_terms(
            self.parts.terms,
            state,
            components=components if self.parts.builder.deepak_mk9 else None,
        )
        # A rare physics blow-up leaves a robot's state non-finite (B0 v2, 3 Dec: 15 of 24576
        # robots in one 24-tick rollout on S0 slopes and terrain); one NaN term poisons the whole
        # PPO batch. End those episodes and give their last tick zero terms.
        is_nonfinite = ~torch.isfinite(term_values).all(dim=1)
        if self.config.max_abs_term_value is not None:
            is_nonfinite = is_nonfinite | (term_values.abs() > self.config.max_abs_term_value).any(
                dim=1
            )
        term_values = torch.where(is_nonfinite[:, None], 0.0, term_values)
        if (mk9_terms := components.get(DEEPAK_MK9_TERM_NAME)) is not None:
            names, weighted = mk9_terms
            self.last_deepak_mk9_terms = (
                names,
                torch.where(is_nonfinite[:, None], 0.0, weighted).sum(0),
            )
        self.last_nonfinite_mask = is_nonfinite
        assert self.commands is not None
        achieved_vx_m_s = state.base_linear_velocity_body_m_s[:, 0]
        self.last_achieved_vx_m_s = torch.where(is_nonfinite, float("nan"), achieved_vx_m_s)
        self.last_raw_stick_vx_m_s = (
            self.command_ramp.current[:, 0].clone()
            if self.command_ramp is not None
            else self.commands.velocity_commands[:, 0].clone()
        )
        self.last_speed_band_index = state.speed_band_index.clone()
        self.last_base_height_m = torch.where(is_nonfinite, float("nan"), state.base_height_m)
        self.last_contact_mask = state.leg_floor_contacts.any(dim=1) | (
            state.self_contact_counts > 0
        )
        assert self.plan is not None
        self.last_curriculum_mask = (
            (~self.plan.is_full_pool).clone() if self.plan.is_full_pool is not None else None
        )
        # Count ticks as integers: float seconds drift (0.18 + 0.02 < 0.2 in float32).
        self.episode_ticks = self.episode_ticks + 1
        length_ticks = torch.round(self.plan.episode_length_s / self.parts.policy_period_s).long()
        is_timed_out = self.episode_ticks >= length_ticks
        terminated = stepped.is_terminated | is_nonfinite
        if self.parts.constraint is not None:
            probabilities = self.parts.constraint.termination_probabilities(
                term_values[:, self.reward_term_count :]
            )
            terminated = terminated | (
                torch.rand(probabilities.shape, generator=self.generator, device=actions.device)
                < probabilities
            )
        dones = terminated | is_timed_out
        self.last_reset_mask = dones
        if self.parts.fixed_batch:
            self._record_metrics(stepped, state, term_values)
            self.command_left_s -= self.parts.policy_period_s
            self._reset_envs(dones, draw_commands=False)
            self._draw_commands(dones | (self.command_left_s <= 0), episode_start_mask=dones)
        else:
            if bool(dones.any()):
                self._reset_envs(dones)
            self._resample_commands(~dones)
        self._step_command_ramp()
        observation = self._observe()
        if self.parts.fixed_batch:
            reset_state = self.reset_builder.build(
                observation.reading, self._context(observation, action_std)
            )
            self.reset_builder.reset(torch.ones_like(dones))
            actor, critic = self._observations(observation, state, reset_state, dones)
        else:
            actor, critic = self._observations(observation, state)
        return EnvironmentStep(actor, critic, term_values, dones, is_timed_out & ~terminated)

    def _record_metrics(self, step: BackendStep, state: S4StepState, terms: Tensor) -> None:
        up = 1 - 2 * step.reading.base_quaternion_wxyz[:, 1:3].square().sum(1)
        fall_height_m = getattr(
            getattr(self.parts.backend, "config", None), "fall_height_m", FALL_HEIGHT_M
        )
        fell = (up < math.cos(FALL_TILT_RAD)) | (step.reading.base_height_m < fall_height_m)
        hits = step.reading.self_contact_counts > 0
        self.last_measured_fall_mask = fell
        self.last_measured_self_contact_mask = hits
        error = (state.base_linear_velocity_body_m_s[:, 0] - state.velocity_commands[:, 0]).abs()
        is_finite = torch.isfinite(error)  # Blown-up robots (see step) leave the speed bands out.
        if self.config.max_abs_term_value is not None:
            is_finite = is_finite & ~self.last_nonfinite_mask
        band_mask = (
            state.speed_band_index[:, None] == torch.arange(SPEED_BAND_COUNT, device=terms.device)
        ) & is_finite[:, None]
        error = torch.where(is_finite, error, 0.0)
        self.last_metrics = torch.cat(
            (
                fell.sum().reshape(1),
                hits.sum().reshape(1),
                (terms[:, self.reward_term_count :] != 0).sum(0),
                band_mask.sum(0),
                (error[:, None] * band_mask).sum(0),
            )
        )
        if self.plan is not None and self.plan.is_full_pool is not None:
            curr = ~self.plan.is_full_pool
            curr_bands = band_mask & curr[:, None]
            self.last_curriculum_metrics = torch.cat(
                (
                    curr.sum().reshape(1),
                    (fell & curr).sum().reshape(1),
                    (hits & curr).sum().reshape(1),
                    ((terms[:, self.reward_term_count :] != 0) & curr[:, None]).sum(0),
                    curr_bands.sum(0),
                    (error[:, None] * curr_bands).sum(0),
                )
            )
        else:
            self.last_curriculum_metrics = None

    def _observe(self) -> BackendStep:
        if self.parts.fixed_batch:
            backend = self.parts.backend
            backend.set_commands(self._stick_command(backend.reading), self.commands.pose_commands)
        return self.parts.backend.observe()

    def _reset_envs(self, env_mask: Tensor, *, draw_commands: bool = True) -> None:
        parts = self.parts
        count = env_mask.numel() if parts.fixed_batch else int(env_mask.sum())
        plan = parts.planner(count)
        if self.plan is None:
            self.plan = plan
        else:
            self.plan = self._merge(plan, env_mask)
        if parts.fixed_batch:
            parts.backend.set_episode_lengths(self.plan.episode_length_s)
        if plan.terrain_indices is not None:
            parts.backend.set_terrain_indices(env_mask, plan.terrain_indices)
        parts.backend.apply_worlds(env_mask, plan.world_values)
        parts.backend.reset(env_mask)
        parts.builder.reset(env_mask)
        if not self.config.is_s3_off and parts.limiter is not None:
            parts.limiter.reset(env_mask)
        parts.belief_stage.reset_envs(env_mask)
        self.governed_command.masked_fill_(env_mask[:, None], 0)
        self.previous_governed_command.masked_fill_(env_mask[:, None], 0)
        self.episode_ticks.masked_fill_(env_mask, 0)
        self.actions.masked_fill_(env_mask[:, None], 0)
        if self.command_ramp is not None:
            self.command_ramp.reset(env_mask)
            self._is_stick_ramping.masked_fill_(env_mask, False)
        if draw_commands:
            self._draw_commands(env_mask, episode_start_mask=env_mask)

    def _merge(self, plan: EpisodePlan, env_mask: Tensor) -> EpisodePlan:
        assert self.plan is not None
        merged = {}
        for name in ("world_values", "episode_length_s", "max_speed_m_s", "total_mass_kg"):
            values = getattr(self.plan, name).clone()
            if self.parts.fixed_batch:
                mask = env_mask[:, None] if values.ndim == 2 else env_mask
                values = torch.where(mask, getattr(plan, name), values)
            else:
                values[env_mask] = getattr(plan, name)
            merged[name] = values
        if self.plan.is_full_pool is not None and plan.is_full_pool is not None:
            values = self.plan.is_full_pool.clone()
            if self.parts.fixed_batch:
                values = torch.where(env_mask, plan.is_full_pool, values)
            else:
                values[env_mask] = plan.is_full_pool
            merged["is_full_pool"] = values
        return EpisodePlan(**merged)

    def _draw_commands(self, env_mask: Tensor, *, episode_start_mask: Tensor | None = None) -> None:
        assert self.plan is not None
        if self.parts.builder.deepak_mk9:
            self.parts.builder.reset_straight_heading(env_mask)
        sampler = self.parts.command_sampler
        speed = self.plan.max_speed_m_s
        if not self.parts.fixed_batch:
            speed = speed[env_mask]
        count = speed.shape[0]
        if self.full_pool_includes_full_speed and self.plan.is_full_pool is not None:
            full_speed_mask = (
                self.plan.is_full_pool
                if self.parts.fixed_batch
                else self.plan.is_full_pool[env_mask]
            )
            draw = sampler.draw(speed, self.region_top_m_s, full_speed_mask=full_speed_mask)
        else:
            draw = sampler.draw(speed, self.region_top_m_s)
        if self.commands is None:
            self.commands = draw
        else:
            for name in (
                "velocity_commands",
                "pose_commands",
                "speed_band_index",
                "uses_heading_driver",
            ):
                values, new = getattr(self.commands, name), getattr(draw, name)
                if self.parts.fixed_batch:
                    mask = env_mask[:, None] if values.ndim == 2 else env_mask
                    values.copy_(torch.where(mask, new, values))
                else:
                    values[env_mask] = new
        interval = sampler.draw_interval_s(count)
        if self.parts.fixed_batch:
            self.command_left_s = torch.where(env_mask, interval, self.command_left_s)
        else:
            self.command_left_s[env_mask] = interval
        self._apply_initial_standstill(env_mask, episode_start_mask)
        if self.command_ramp is not None:
            ramp_share = sampler.config.ramp_share
            is_ramped = (
                torch.rand(env_mask.shape, generator=self.generator, device=env_mask.device)
                < ramp_share
            )
            self.command_ramp.set_targets(env_mask, self.commands.velocity_commands, is_ramped)

    def _apply_initial_standstill(
        self, env_mask: Tensor, episode_start_mask: Tensor | None
    ) -> None:
        assert self.commands is not None
        sampler_config = getattr(self.parts.command_sampler, "config", None)
        stand_share = getattr(sampler_config, "initial_standstill_share", 0.0)
        if stand_share <= 0.0 or episode_start_mask is None or not bool(episode_start_mask.any()):
            return
        is_stand = episode_start_mask & (
            torch.rand(env_mask.shape, generator=self.generator, device=env_mask.device)
            < stand_share
        )
        if not bool(is_stand.any()):
            return
        self.commands.velocity_commands.masked_fill_(is_stand[:, None], 0.0)
        self.commands.speed_band_index.masked_fill_(is_stand, 0)
        self.commands.uses_heading_driver.masked_fill_(is_stand, False)
        assert sampler_config is not None
        low_s, high_s = sampler_config.initial_standstill_s
        stand_s = low_s + (high_s - low_s) * torch.rand(
            env_mask.shape, generator=self.generator, device=env_mask.device
        )
        self.command_left_s = torch.where(is_stand, stand_s, self.command_left_s)

    def _step_command_ramp(self) -> None:
        if self.command_ramp is not None:
            _, self._is_stick_ramping = self.command_ramp.step(self.parts.policy_period_s)

    def _resample_commands(self, env_mask: Tensor) -> None:
        self.command_left_s = self.command_left_s - self.parts.policy_period_s
        is_due = env_mask & (self.command_left_s <= 0.0)
        if self.parts.fixed_batch or bool(is_due.any()):
            self._draw_commands(is_due)

    def _stick_command(self, reading: SimulatorReading) -> Tensor:
        """Return float32 (num_envs, 3): the drawn command; R7 robots get wz from the driver."""
        assert self.commands is not None
        stick = (
            self.command_ramp.current.clone()
            if self.command_ramp is not None
            else self.commands.velocity_commands.clone()
        )
        yaw = yaw_rad(reading.base_quaternion_wxyz)
        error_rad = (
            torch.remainder(self.heading_target_rad - yaw + torch.pi, 2 * torch.pi) - torch.pi
        )
        driver_rate = heading_driver_turn_rate(error_rad, self.config.heading_gain_per_s)
        stick[:, 2] = torch.where(self.commands.uses_heading_driver, driver_rate, stick[:, 2])
        return stick

    def _is_command_ramping(self, stick: Tensor) -> Tensor:
        """Return bool (num_envs,): the C7 launch / brake phase."""
        deadband_m_s2 = self.config.governor_rate_deadband_m_s2
        if deadband_m_s2 is None:
            ramping = (stick - self.governed_command).abs().amax(dim=1) > RAMP_TOLERANCE
        else:
            change_m_s = self.governed_command[:, 0] - self.previous_governed_command[:, 0]
            ramping = (change_m_s / self.parts.policy_period_s).abs() > deadband_m_s2
        if self.command_ramp is not None:
            ramping = ramping | self._is_stick_ramping
        return ramping

    def _context(self, stepped: BackendStep, action_std: Tensor | None = None) -> TickContext:
        assert self.commands is not None and self.plan is not None
        stick = self._stick_command(stepped.reading)
        count = stick.shape[0]
        return TickContext(
            velocity_commands=self.governed_command.clone(),
            pose_commands=self.commands.pose_commands,
            is_command_ramping=self._is_command_ramping(stick),
            heading_target_rad=self.heading_target_rad,
            actions=self.actions,
            action_std=(
                action_std
                if action_std is not None
                else torch.zeros(count, 16, device=self.actions.device)
            ),
            max_speed_m_s=self.plan.max_speed_m_s,
            total_mass_kg=self.plan.total_mass_kg,
            speed_band_index=self.commands.speed_band_index,
            # A tensor under S0 loop_rate (one period per robot); a float is the fixed 0.02 s.
            policy_period_s=(
                self.parts.policy_period_s
                if isinstance(self.parts.policy_period_s, Tensor)
                else None
            ),
        )

    def _observations(
        self,
        observed: BackendStep,
        state: S4StepState,
        reset_state: S4StepState | None = None,
        reset_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        parts = self.parts
        assert self.plan is not None
        belief = parts.belief_stage(observed.belief_channels)
        stick = self._stick_command(observed.reading)
        self.previous_governed_command = self.governed_command
        if self.config.is_s3_off:
            # S3 removed: nothing governs the stick, and the actor gets no S3 information.
            self.governed_command = stick.detach().clone()
            contract = belief.new_zeros((belief.shape[0], parts.layout.contract_size))
        else:
            assert parts.limiter is not None and parts.belief_view is not None
            # One S2 network so far: no ensemble spread until the D33 ensemble exists.
            spread = belief.new_zeros(belief.shape[0], GAUSS_HEAD_COUNT)
            contract = parts.limiter(stick, parts.belief_view(belief), spread, observed.frame)
            self.governed_command = contract[:, COMMAND_SLOT].detach().clone()
        if parts.builder.deepak_mk9:
            parts.builder.latch_straight_heading(
                self.governed_command, observed.reading.base_quaternion_wxyz
            )
        actor = assemble_actor_observations(observed.frame, belief, contract, parts.layout)
        if self.config.actor_observation_clip is not None:
            actor = actor.clamp(
                -self.config.actor_observation_clip, self.config.actor_observation_clip
            )
        worlds = self.plan.world_values
        if parts.fixed_batch:
            # A left-right reflection inverts the grip ratio, so store its logarithm.
            worlds = torch.cat((worlds[:, :-1], worlds[:, -1:].log()), dim=1)
        critic = assemble_critic_observations(actor, state, worlds)
        if reset_state is not None:
            reset_critic = assemble_critic_observations(actor, reset_state, worlds)
            critic = torch.where(reset_mask[:, None], reset_critic, critic)
        if parts.wheel_terrain_height is not None:
            critic = torch.cat((critic, parts.wheel_terrain_height(observed.reading).float()), 1)
        return actor, critic
