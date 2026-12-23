"""The S2 belief vector (one definition, 113 numbers) and the limiter's view of it."""

from pathlib import Path
from types import SimpleNamespace

import torch

from deep.s2.belief_vector import (
    AMOUNT_HEAD_NAMES,
    BELIEF_COLUMN_NAMES,
    PROBABILITY_HEAD_NAMES,
    S2_BELIEF_SIZE,
    TWO_PART_HEAD_NAMES,
    belief_column,
    check_two_part_heads,
    column_unit,
)
from deep.s2.networks.h1_parts import _spike_predictions
from deep.s3.limiter.belief_layout import (
    GAUSS_HEAD_COUNT,
    GAUSS_HEAD_NAMES,
    LIMITER_FEATURE_COUNT,
    LimiterBeliefView,
    bern_column,
    gauss_column,
)
from deep.s4.export.protocol import ACTOR_INPUT_SIZE
from deep.s4.observations import ActorObservationLayout
from tests.s3 import run_checks


def _random_belief(batch_size: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    belief = torch.randn(batch_size, S2_BELIEF_SIZE, generator=generator)
    for name in BELIEF_COLUMN_NAMES:
        if name.endswith((".sigma", ".p")):
            column = BELIEF_COLUMN_NAMES.index(name)
            belief[:, column] = torch.rand(batch_size, generator=generator)
    return belief


def test_counts_are_frozen(_output: Path) -> None:
    counts = (len(AMOUNT_HEAD_NAMES), len(TWO_PART_HEAD_NAMES), len(PROBABILITY_HEAD_NAMES))
    print(f"S2 belief: amounts {counts[0]}, two-part {counts[1]}, yes/no {counts[2]}")
    print(f"S2 belief size {S2_BELIEF_SIZE}; limiter features {LIMITER_FEATURE_COUNT}")
    print(f"actor input {ActorObservationLayout().size} = 60 + {S2_BELIEF_SIZE} + 37")
    assert counts == (32, 12, 13)  # s4-st-in
    assert S2_BELIEF_SIZE == 113 and len(set(BELIEF_COLUMN_NAMES)) == 113
    assert GAUSS_HEAD_COUNT == 44 and LIMITER_FEATURE_COUNT == 101
    assert ActorObservationLayout().size == ACTOR_INPUT_SIZE == 210
    assert BELIEF_COLUMN_NAMES[:3] == ("vx.mu", "vx.sigma", "vy.mu")
    assert BELIEF_COLUMN_NAMES[64:67] == ("grip.p", "grip.mu", "grip.sigma")
    assert BELIEF_COLUMN_NAMES[-1] == "fall_h10.p"
    assert {column_unit(name) for name in BELIEF_COLUMN_NAMES} <= {
        "m/s",
        "m",
        "1",
        "kg",
        "deg",
        "N",
        "m^2",
        "ms",
        "s",
        "ohm",
    }
    assert column_unit("slope.mu") == "deg" and column_unit("grip.p") == "1"


def test_two_part_check(_output: Path) -> None:
    check_two_part_heads(list(TWO_PART_HEAD_NAMES))
    try:
        check_two_part_heads(["grip", "motor"])
    except ValueError as error:
        assert "missing" in str(error) and "slope" in str(error)
    else:
        raise AssertionError("a different spike head set must be refused")


def test_view_passes_amounts_and_probabilities(_output: Path) -> None:
    belief = _random_belief(5, seed=0)
    view = LimiterBeliefView(torch.linspace(0.0, 1.0, len(TWO_PART_HEAD_NAMES)))
    mean, sigma, probability = view(belief)
    assert mean.shape == sigma.shape == (5, 44) and probability.shape == (5, 13)
    for name in AMOUNT_HEAD_NAMES:
        torch.testing.assert_close(
            mean[:, gauss_column(name)], belief[:, belief_column(name, "mu")]
        )
        torch.testing.assert_close(
            sigma[:, gauss_column(name)], belief[:, belief_column(name, "sigma")]
        )
    for name in PROBABILITY_HEAD_NAMES:
        torch.testing.assert_close(
            probability[:, bern_column(name)], belief[:, belief_column(name, "p")]
        )


def test_view_mixture_equals_s2_code(_output: Path) -> None:
    """Two-part heads: the view reproduces deep.s2.networks.h1_parts._spike_predictions."""
    belief = _random_belief(6, seed=1).double()
    by_order = dict.fromkeys(TWO_PART_HEAD_NAMES, 0.0) | {"grip": 1.0, "motor": 0.8, "tick_s": 0.02}
    spike_values = torch.tensor([by_order[name] for name in TWO_PART_HEAD_NAMES])
    mean, sigma, _ = LimiterBeliefView(spike_values)(belief)
    positions = tuple(gauss_column(name) for name in TWO_PART_HEAD_NAMES)
    model = SimpleNamespace(
        config=SimpleNamespace(spike_positions=positions),
        gauss_indices=list(range(GAUSS_HEAD_COUNT)),
        sc=SimpleNamespace(
            spike_value=torch.tensor([by_order.get(name, 0.0) for name in GAUSS_HEAD_NAMES])
        ),
    )
    off_spike_mean = torch.stack(
        [belief[:, belief_column(name, "mu")] for name in GAUSS_HEAD_NAMES], dim=1
    )
    off_spike_sigma = torch.stack(
        [belief[:, belief_column(name, "sigma")] for name in GAUSS_HEAD_NAMES], dim=1
    )
    spike_probability = torch.stack(
        [belief[:, belief_column(name, "p")] for name in TWO_PART_HEAD_NAMES], dim=1
    )
    logits = torch.log(spike_probability / (1 - spike_probability))
    expected = _spike_predictions(model, logits, off_spike_mean, off_spike_sigma)
    torch.testing.assert_close(mean, expected["mean"])
    torch.testing.assert_close(sigma, expected["spread"])
    # A hand case: p = 0.5, v = 1, mu = 0, sigma = 0 -> mean 0.5, spread 0.5.
    grip = torch.zeros(1, S2_BELIEF_SIZE, dtype=torch.float64)
    grip[0, belief_column("grip", "p")] = 0.5
    hand_mean, hand_sigma, _ = LimiterBeliefView(spike_values)(grip)
    assert abs(float(hand_mean[0, gauss_column("grip")]) - 0.5) < 1e-12
    assert abs(float(hand_sigma[0, gauss_column("grip")]) - 0.5) < 1e-12


def test_view_is_finite_for_rounded_probabilities(_output: Path) -> None:
    # A spike probability a hair above 1 (rounding) must not give a NaN sigma (seen at export).
    belief = _random_belief(2, seed=3)
    for name in TWO_PART_HEAD_NAMES:
        belief[:, belief_column(name, "p")] = torch.tensor([1.0003, -0.0002])
    view = LimiterBeliefView(torch.linspace(0.0, 1.0, len(TWO_PART_HEAD_NAMES)))
    mean, sigma, _probability = view(belief)
    assert torch.isfinite(mean).all() and torch.isfinite(sigma).all()
    assert (sigma >= 0).all()


def test_view_scripts(_output: Path) -> None:
    view = LimiterBeliefView(torch.zeros(len(TWO_PART_HEAD_NAMES)))
    scripted = torch.jit.script(view)
    belief = _random_belief(3, seed=2)
    for eager_part, scripted_part in zip(view(belief), scripted(belief), strict=True):
        torch.testing.assert_close(eager_part, scripted_part)


def run(output_dir: Path) -> list[tuple[str, str, str]]:
    """Run the belief layout checks."""
    return run_checks(output_dir, globals())
