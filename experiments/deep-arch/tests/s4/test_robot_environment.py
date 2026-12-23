"""Tests for the S4 robot environment orchestration with a stand-in simulator backend (CPU)."""

import math
import traceback

import torch

from deep.s2.belief_vector import S2_BELIEF_SIZE, TWO_PART_HEAD_NAMES
from deep.s3.limiter.belief_layout import LimiterBeliefView
from deep.s3.limiter.limiter import S3Limiter
from deep.s4.commands.sampler import JoystickCommandSampler
from deep.s4.env.robot_environment import (
    BackendStep,
    EpisodePlan,
    RobotEnvironment,
    RobotEnvironmentConfig,
    RobotEnvironmentParts,
)
from deep.s4.env.state_builder import S4StateBuilder, SimulatorReading
from deep.s4.observations.belief import BeliefStage
from deep.s4.observations.layout import ActorObservationLayout
from deep.s4.state import zero_state
from tests.s3.limiter_fixtures import make_config
from tests.s4.test_draws import _command_config
from tests.s4.test_terms import TERMS

ENV_COUNT = 3
PERIOD_S = 0.02
WORLD_SIZE = 5


class FakeBackend:
    """Robots that stand still; robot 1 falls on its third step; worlds and resets recorded."""

    def __init__(self) -> None:
        self.env_count = ENV_COUNT
        self.step_count = 0
        self.reset_masks: list[torch.Tensor] = []
        self.world_rows = 0

    def apply_worlds(self, env_mask, world_values):
        assert world_values.shape == (int(env_mask.sum()), WORLD_SIZE)
        self.world_rows += world_values.shape[0]

    def reset(self, env_mask):
        self.reset_masks.append(env_mask.clone())

    def _report(self, is_terminated):
        zeros = torch.zeros(ENV_COUNT, 16)
        reading = SimulatorReading(
            base_quaternion_wxyz=torch.tensor([[1.0, 0, 0, 0]] * ENV_COUNT),
            base_linear_velocity_world_m_s=torch.zeros(ENV_COUNT, 3),
            base_angular_velocity_world_rad_s=torch.zeros(ENV_COUNT, 3),
            base_height_m=torch.full((ENV_COUNT,), 0.45),
            joint_positions_rad=zeros,
            joint_velocities_rad_s=zeros,
            applied_torques_nm=zeros,
            torque_lower_limits_nm=torch.full((ENV_COUNT, 16), -20.0),
            torque_upper_limits_nm=torch.full((ENV_COUNT, 16), 20.0),
            wheel_normal_force_n=torch.full((ENV_COUNT, 4), 40.0),
            wheel_contact_slip_m_s=torch.zeros(ENV_COUNT, 4),
            leg_floor_force_n=torch.zeros(ENV_COUNT, 12),
            self_contact_counts=torch.zeros(ENV_COUNT, dtype=torch.int64),
            self_contact_max_force_n=torch.zeros(ENV_COUNT),
            min_self_clearance_m=torch.full((ENV_COUNT,), 0.05),
            fk_clearances_m=torch.tensor([[0.1, 0.3, 0.3]] * ENV_COUNT),
        )
        frame = torch.zeros(ENV_COUNT, 60)
        frame[:, 5] = -1.0  # gravity straight down in the frame's gravity slot region
        return BackendStep(reading, frame, torch.zeros(ENV_COUNT, 8), is_terminated)

    def step(self, actions):
        assert actions.shape == (ENV_COUNT, 16)
        self.step_count += 1
        terminated = torch.zeros(ENV_COUNT, dtype=torch.bool)
        terminated[1] = self.step_count == 3
        return self._report(terminated)

    def observe(self):
        return self._report(torch.zeros(ENV_COUNT, dtype=torch.bool))


class ConstantBelief(torch.nn.Module):
    """A streaming S2 stand-in: mid-range probabilities, small sigmas, records resets."""

    def __init__(self) -> None:
        super().__init__()
        self.resets = 0

    def reset_envs(self, env_mask):
        self.resets += int(env_mask.sum())

    def forward(self, channels):
        belief = torch.full((channels.shape[0], S2_BELIEF_SIZE), 0.1)
        return belief


def _planner(count):
    return EpisodePlan(
        world_values=torch.zeros(count, WORLD_SIZE),
        episode_length_s=torch.full((count,), 10 * PERIOD_S),  # time-out after 10 ticks
        max_speed_m_s=torch.full((count,), 6.0),
        total_mass_kg=torch.full((count,), 15.0),
    )


def _environment(backend=None, *, is_s3_off=False):
    backend = FakeBackend() if backend is None else backend
    belief = ConstantBelief()
    parts = RobotEnvironmentParts(
        backend=backend,
        planner=_planner,
        command_sampler=JoystickCommandSampler(_command_config(), seed=0),
        belief_stage=BeliefStage(belief, S2_BELIEF_SIZE),
        belief_view=LimiterBeliefView(torch.zeros(len(TWO_PART_HEAD_NAMES))),
        limiter=S3Limiter(make_config(), ENV_COUNT),
        terms=TERMS,
        builder=S4StateBuilder(ENV_COUNT, PERIOD_S, 0.8),
        layout=ActorObservationLayout(),
        policy_period_s=PERIOD_S,
    )
    config = RobotEnvironmentConfig(
        region_top_m_s=11.0, heading_gain_per_s=0.5, is_s3_off=is_s3_off
    )
    return RobotEnvironment(parts, config), backend, belief


def test_reset_shapes_and_sizes():
    environment, backend, belief = _environment()
    actor, critic = environment.reset()
    assert actor.shape == (ENV_COUNT, 210) and environment.actor_observation_size == 210
    assert critic.shape == (ENV_COUNT, environment.critic_observation_size)
    assert critic.shape[1] > actor.shape[1] + WORLD_SIZE
    assert torch.isfinite(actor).all() and torch.isfinite(critic).all()
    assert backend.world_rows == ENV_COUNT and belief.resets == ENV_COUNT
    assert len(environment.term_names) == len(TERMS)


def test_steps_terms_terminations_and_time_outs():
    environment, backend, _belief = _environment()
    environment.reset()
    std = torch.full((ENV_COUNT, 16), 0.2)
    outcomes = [environment.step(torch.zeros(ENV_COUNT, 16), std) for _ in range(10)]
    for step in outcomes:
        assert step.term_values.shape == (ENV_COUNT, len(TERMS))
        assert torch.isfinite(step.term_values).all()
    # Robot 1 falls on step 3: done, not a time-out, and only it is reset then.
    assert outcomes[2].dones.tolist() == [False, True, False]
    assert not bool(outcomes[2].time_outs.any())
    assert backend.reset_masks[1].tolist() == [False, True, False]
    # Robots 0 and 2 time out at the end of their 10-tick episode.
    assert outcomes[9].dones[0] and outcomes[9].time_outs[0] and outcomes[9].time_outs[2]
    assert not bool(outcomes[9].dones[1])  # robot 1 restarted at step 3


class BlowUpBackend(FakeBackend):
    """Robot 2's joint speeds turn NaN on step 2 while its base height stays finite."""

    def step(self, actions):
        stepped = super().step(actions)
        if self.step_count == 2:
            stepped.reading.joint_velocities_rad_s[2] = float("nan")
        return stepped


def test_nonfinite_state_ends_episode_with_zero_terms():
    environment, backend, _belief = _environment(BlowUpBackend())
    environment.reset()
    std = torch.full((ENV_COUNT, 16), 0.2)
    outcomes = [environment.step(torch.zeros(ENV_COUNT, 16), std) for _ in range(3)]
    assert all(bool(torch.isfinite(step.term_values).all()) for step in outcomes)
    assert outcomes[1].dones.tolist() == [False, False, True]
    assert not bool(outcomes[1].time_outs[2])
    assert float(outcomes[1].term_values[2].abs().sum()) == 0.0
    assert backend.reset_masks[1].tolist() == [False, False, True]  # [0] is the first reset
    # Speed-band metrics skip the blown-up robot instead of turning NaN (GPU fixed-batch logging).
    state = zero_state(ENV_COUNT)
    state.base_linear_velocity_body_m_s[2] = float("nan")
    environment._record_metrics(backend.observe(), state, torch.zeros(ENV_COUNT, len(TERMS)))
    assert bool(torch.isfinite(environment.last_metrics).all())


def test_heading_driver_and_governed_command():
    environment, _backend, _belief = _environment()
    environment.reset()
    environment.commands.uses_heading_driver[:] = True
    environment.heading_target_rad[:] = math.pi / 4
    stick = environment._stick_command(environment.parts.backend.observe().reading)
    assert bool((stick[:, 2] > 0).all())  # turns toward the target heading
    environment.step(torch.zeros(ENV_COUNT, 16), torch.zeros(ENV_COUNT, 16))
    # The governed command u comes from the limiter contract and stays finite.
    assert environment.governed_command.shape == (ENV_COUNT, 3)
    assert torch.isfinite(environment.governed_command).all()


def test_s3_off_scores_the_stick_and_zeroes_the_contract_inputs():
    environment, _backend, _belief = _environment(is_s3_off=True)
    environment.reset()
    environment.commands.velocity_commands[:] = torch.tensor([9.0, 0.5, 0.3])
    environment.commands.uses_heading_driver[:] = False
    step = environment.step(torch.zeros(ENV_COUNT, 16), torch.zeros(ENV_COUNT, 16))
    actor = step.actor_observations
    stick = torch.tensor([9.0, 0.5, 0.3]).expand(ENV_COUNT, 3)
    # No limiter ramp or cap: the full 9 m/s stick is what the robot is scored on.
    assert torch.allclose(environment.governed_command, stick)
    contract_slice = environment.parts.layout.block_slices["s3_contract"]
    assert bool((actor[:, contract_slice] == 0).all())
    # With S3 on, the same stick is ramped by the limiter on the first tick.
    governed, _b, _c = _environment()
    governed.reset()
    governed.commands.velocity_commands[:] = torch.tensor([9.0, 0.5, 0.3])
    governed.commands.uses_heading_driver[:] = False
    governed.step(torch.zeros(ENV_COUNT, 16), torch.zeros(ENV_COUNT, 16))
    assert not torch.allclose(governed.governed_command, stick)


def run():
    results = []
    for name, check in sorted(globals().items()):
        if name.startswith("test_"):
            try:
                check()
                results.append((name, "pass", ""))
            except Exception:
                results.append((name, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    for name, status, note in run():
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
