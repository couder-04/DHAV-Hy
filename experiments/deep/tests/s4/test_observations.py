"""Freeze the S4 actor and critic input layouts and check the belief stage."""

import traceback

import torch
from torch import nn

from deep.s4.observations import (
    PRIVILEGED_STATE_FIELDS,
    ActorObservationLayout,
    BeliefStage,
    assemble_actor_observations,
    assemble_critic_observations,
    privileged_state_size,
)
from deep.s4.state import zero_state


class _ConstantBelief(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size
        self.reset_count = 0

    def reset_envs(self, env_mask):
        self.reset_count += int(env_mask.sum())

    def forward(self, channels):
        return torch.ones(channels.shape[0], self.size)


def test_actor_layout_is_frozen():
    layout = ActorObservationLayout()
    assert layout.size == 210
    assert layout.block_slices == {
        "s1_frame": slice(0, 60),
        "s2_belief": slice(60, 173),
        "s3_contract": slice(173, 210),
    }
    observations = assemble_actor_observations(
        torch.zeros(4, 60), torch.ones(4, 113), torch.full((4, 37), 2.0), layout
    )
    assert observations.shape == (4, 210)
    assert float(observations[:, 60:173].min()) == 1.0 and float(observations[:, 173:].min()) == 2.0


def test_actor_layout_rejects_wrong_block():
    try:
        assemble_actor_observations(
            torch.zeros(1, 60), torch.zeros(1, 112), torch.zeros(1, 37), ActorObservationLayout()
        )
    except ValueError:
        return
    raise AssertionError("a belief of the wrong size must be rejected")


def test_critic_layout_is_frozen():
    assert PRIVILEGED_STATE_FIELDS[0] == "base_linear_velocity_body_m_s"
    assert PRIVILEGED_STATE_FIELDS[-1] == "episode_time_s"
    assert privileged_state_size() == 177
    state = zero_state(3)
    critic = assemble_critic_observations(torch.zeros(3, 210), state, torch.zeros(3, 5))
    assert critic.shape == (3, 210 + 177 + 5)


def test_belief_stage_checks_size_and_resets():
    network = _ConstantBelief(113)
    stage = BeliefStage(network, 113)
    assert stage(torch.zeros(2, 30)).shape == (2, 113)
    stage.reset_envs(torch.tensor([True, False]))
    assert network.reset_count == 1
    try:
        BeliefStage(_ConstantBelief(100), 113)(torch.zeros(2, 30))
    except ValueError:
        return
    raise AssertionError("a belief of the wrong size must be rejected")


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
