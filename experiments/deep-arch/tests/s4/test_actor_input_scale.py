"""CPU tests for the actor input scale (5 Dec 2026): large S2 inputs scaled to ~1, same outputs."""

import traceback
from types import SimpleNamespace

import torch

from deep.s4.actor.deterministic import DeterministicActor
from deep.s4.actor.input_scale import fit_input_scale, input_scale_from_samples
from deep.s4.actor.network import ActionLayout, ActorConfig, SquashedGaussianActor

OBSERVATION_SIZE = 6
LAYOUT = ActionLayout(action_bounds=(0.5, 0.5, 20.0), is_wheel=(False, False, True))


def _actor(seed: int = 0) -> SquashedGaussianActor:
    torch.manual_seed(seed)
    return SquashedGaussianActor(
        OBSERVATION_SIZE,
        LAYOUT,
        ActorConfig(initial_action_std=0.3, action_std_floor=0.05, hidden_sizes=(16, 8)),
    )


def _inputs() -> torch.Tensor:
    torch.manual_seed(1)
    inputs = torch.randn(64, OBSERVATION_SIZE)
    inputs[:, 2] *= 40.0  # a delay in ms
    inputs[:, 4] *= 8.0  # a payload in kg
    return inputs


def test_rescale_keeps_actions_and_spread():
    actor = _actor()
    inputs = _inputs()
    before = actor(inputs)
    actor.rescale_inputs(torch.tensor([1.0, 1.0, 0.025, 1.0, 0.125, 1.0]))
    after = actor(inputs)
    torch.testing.assert_close(after.mean, before.mean, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(actor.act_deterministic(inputs), before.deterministic_actions())
    torch.testing.assert_close(actor.input_scale, torch.tensor([1.0, 1.0, 0.025, 1.0, 0.125, 1.0]))


def test_rescale_rejects_bad_factors():
    actor = _actor()
    for bad in (torch.ones(OBSERVATION_SIZE - 1), torch.tensor([1.0, 0.0, 1.0, 1.0, 1.0, 1.0])):
        try:
            actor.rescale_inputs(bad)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_old_checkpoint_without_scale_loads_unscaled():
    actor = _actor()
    saved = {k: v for k, v in actor.state_dict().items() if k != "input_scale"}
    fresh = _actor(seed=3)
    fresh.load_state_dict(saved)
    torch.testing.assert_close(fresh.input_scale, torch.ones(OBSERVATION_SIZE))
    inputs = _inputs()
    torch.testing.assert_close(fresh.act_deterministic(inputs), actor.act_deterministic(inputs))


def test_scaled_actor_round_trips_and_exports():
    actor = _actor()
    actor.rescale_inputs(torch.tensor([1.0, 1.0, 0.025, 1.0, 0.125, 1.0]))
    reloaded = _actor(seed=5)
    reloaded.load_state_dict(actor.state_dict())
    inputs = _inputs()
    torch.testing.assert_close(reloaded.act_deterministic(inputs), actor.act_deterministic(inputs))
    exported = torch.jit.script(DeterministicActor(actor).eval())
    torch.testing.assert_close(exported(inputs), actor.act_deterministic(inputs))


def test_scale_from_samples_maps_quantile_to_one():
    samples = torch.zeros(101, 3)
    samples[:, 0] = torch.linspace(0.0, 0.5, 101)  # already small: factor 1
    samples[:, 1] = torch.linspace(0.0, 50.0, 101)  # p99 = 49.5 -> 1 / 49.5
    samples[:, 2] = -torch.linspace(0.0, 10.0, 101)  # magnitude counts: p99 = 9.9
    scale = input_scale_from_samples(samples)
    torch.testing.assert_close(scale, torch.tensor([1.0, 1.0 / 49.5, 1.0 / 9.9]))


class _FakeEnvironment:
    """Returns the same raw inputs every tick; records nothing else."""

    def __init__(self, inputs: torch.Tensor) -> None:
        self.inputs = inputs

    def reset(self):
        return self.inputs, None

    def step(self, actions, action_std):
        del actions, action_std
        return SimpleNamespace(actor_observations=self.inputs)


def test_fit_scales_large_inputs_and_keeps_actions():
    actor = _actor()
    inputs = _inputs()
    before = actor.act_deterministic(inputs)
    scale = fit_input_scale(_FakeEnvironment(inputs), actor, ticks=3)
    assert float(scale[2]) < 0.1 and float(scale[4]) < 0.5
    assert bool((scale[[0, 1, 3, 5]] > 0.3).all())
    torch.testing.assert_close(actor.act_deterministic(inputs), before, rtol=1e-5, atol=1e-5)
    reaching = (inputs * actor.input_scale).abs()
    assert float(torch.quantile(reaching, 0.99, dim=0).max()) <= 1.0 + 1e-5


def run() -> list[tuple[str, str, str]]:
    """Run all actor input-scale tests."""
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
