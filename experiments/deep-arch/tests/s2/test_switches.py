"""Check the Round 2 network and feature switches on hand-computed CPU cases."""

import math
import traceback

import numpy as np
import torch

from deep.s1.frame_layout import FRAME_SLICES, JOINT_SPEED_SCALE
from deep.s2.features import FeatureBuilder, FeatureConfig, FeatureStream
from deep.s2.networks import GuesserConfig, build, to_units
from deep.s2.networks.chunk import ChunkClock
from deep.s2.networks.driver_judge import DriverJudge
from deep.s2.networks.evidence import EvidenceStore
from deep.s2.networks.lru import LRUBlock
from deep.s2.networks.store_updates import StoreUpdates, evidence_sums
from deep.training.preparation import resolved_sigma_floors
from deep.training.run_config import ROUND2_NET_DEFAULTS


def tiny_model(arm, **options):
    torch.manual_seed(19)
    config = GuesserConfig(
        0,
        3,
        ["gauss"] * 3 + ["bern"],
        {},
        extra={"arch": arm, "scale": 0.12, **options},
    )
    return build(config, 0)


def test_switches_off():
    inputs = torch.arange(36, dtype=torch.float32).reshape(2, 6, 3) / 36
    for arm in ("tcn_store", "tcn", "lru", "attn_full"):
        implicit = tiny_model(arm)
        explicit = tiny_model(arm, **ROUND2_NET_DEFAULTS, driver_adversary=None)
        for name, expected in implicit(None, inputs).items():
            assert torch.equal(explicit(None, inputs)[name], expected), (arm, name)
    frames = np.zeros((3, 60))
    implicit_values = FeatureBuilder().batch(frames)
    explicit_values = FeatureBuilder({"physics_inputs": False}).batch(frames)
    for expected, actual in zip(implicit_values, explicit_values, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_leak_and_ground_scope():
    periods_s = torch.tensor([[1.0, 2.0, 4.0]])
    weight = torch.ones((1, 3, 2))
    readings = 2.0 * weight
    settings = StoreUpdates.from_options(
        {"store_leak_s": 12.0, "store_leak_scope": "ground_heads"}, ["grip", "motor"]
    )
    precision, weighted_sum = evidence_sums(weight, readings, None, periods_s, settings)
    expected_precision, expected_sum = 1.0, 0.0
    for period_s in (1.0, 2.0, 4.0):
        keep = math.exp(-period_s / 12.0)
        expected_precision = keep * expected_precision + 1
        expected_sum = keep * expected_sum + 2
    torch.testing.assert_close(precision[0, -1], torch.tensor([expected_precision, 4.0]))
    torch.testing.assert_close(weighted_sum[0, -1], torch.tensor([expected_sum, 6.0]))


def test_lru_cap():
    block = LRUBlock(2, 2, keep_cap_s=12.0)
    with torch.no_grad():
        block.gate_a.weight.zero_()
        block.gate_a.bias.zero_()
        block.log_lam.copy_(torch.tensor([50.0, 0.0]))
    periods_s = torch.tensor([[1.0, 4.0]])
    keep, _ = block.coeffs(torch.zeros((1, 2, 2)), periods_s=periods_s)
    expected = torch.tensor([[[math.exp(-1 / 12), 0.5**4], [math.exp(-4 / 12), 0.5**4]]])
    torch.testing.assert_close(keep, expected)


def test_surprise():
    weight = torch.ones((1, 1, 3))
    reading = torch.tensor([[[3.51, 3.50, 3.49]]])
    prior = (torch.full((1, 3), 4.0), torch.full((1, 3), 8.0))
    settings = StoreUpdates(leak_s=12.0, surprise_k=3.0)
    precision, weighted_sum = evidence_sums(weight, reading, prior, torch.tensor([[6.0]]), settings)
    keep = math.exp(-0.5)
    torch.testing.assert_close(precision, 1 + keep * torch.tensor([[[1.0, 4.0, 4.0]]]))
    torch.testing.assert_close(weighted_sum, reading + keep * torch.tensor([[[2.0, 8.0, 8.0]]]))


def test_fast_and_slow():
    store = EvidenceStore(1, 1, StoreUpdates(fast_s=2.0))
    with torch.no_grad():
        store.w.weight.zero_()
        store.w.bias.fill_(math.log(math.expm1(1.0)))
        store.z.weight.zero_()
        store.z.bias.fill_(2.0)
    period_s = 2.0
    periods_s = torch.full((1, 2), period_s)
    reads = store(torch.zeros((1, 2, 1)), periods_s=periods_s)
    keep = math.exp(-period_s / 2.0)
    fast_precision = keep * keep + keep + 1
    fast_sum = 2 * (keep + 1)
    expected = [
        4 / 3,
        3**-0.5,
        math.log(3),
        fast_sum / fast_precision,
        fast_precision**-0.5,
        math.log(fast_precision),
    ]
    torch.testing.assert_close(reads[0, -1], torch.tensor(expected))


def test_store_routing():
    model = tiny_model(
        "tcn_store",
        store_per_constant=True,
        head_names=["grip", "slope", "tick_s", "contact_FL"],
        store_fast_s=2.0,
    )
    assert model.store.w.out_features == 2
    features = torch.zeros((1, 1, model.trunk_width + 12), requires_grad=True)
    with torch.no_grad():
        for projection in model.heads.store_projections:
            projection.weight.fill_(1)
    outputs = model.heads(features)
    gradients = []
    for head_index in range(3):
        gradients.append(
            torch.autograd.grad(outputs["mu"][..., head_index].sum(), features, retain_graph=True)[
                0
            ][..., -12:]
        )
    torch.testing.assert_close(gradients[0], torch.tensor([[[1.0, 0.0] * 6]]))
    torch.testing.assert_close(gradients[1], torch.zeros((1, 1, 12)))
    torch.testing.assert_close(gradients[2], torch.tensor([[[0.0, 1.0] * 6]]))


def test_physics_inputs():
    frames = np.zeros((2, 60))
    poses_rad = frames[:, FRAME_SLICES["joint_positions"]].reshape(2, 4, 4)
    speeds_rad_s = frames[:, FRAME_SLICES["joint_speeds"]].reshape(2, 4, 4)
    poses_rad[1, 0, 1:3] = (math.pi / 3, -math.pi / 3)
    speeds_rad_s[:, 0, 1:] = (2, -1, 10)
    speeds_rad_s[:, 1, 3] = 1
    speeds_rad_s *= JOINT_SPEED_SCALE
    frames[:, FRAME_SLICES["gravity_body_frame"]] = (0, 1, 0)
    config = FeatureConfig(physics_inputs=True)
    values, fill = FeatureBuilder(config).batch(frames)
    expected_speed_m_s = np.array([0.86 + 0.50 + 0.221, 0.86 + 0.25 + 0.221])
    np.testing.assert_allclose(values[:, 0], expected_speed_m_s)
    np.testing.assert_allclose(values[:, 1], 0.086)
    np.testing.assert_allclose(values[:, 4], 0.86 - expected_speed_m_s)
    np.testing.assert_allclose(values[:, 8], 0.0)
    np.testing.assert_allclose(values[:, 9], -2 * (0.0535 + 0.09435 + 0.04596966))
    assert not fill.any() and len(config.names()) == 10
    torch_values, torch_fill = FeatureBuilder(config).batch_torch(torch.as_tensor(frames))
    stream_values, stream_fill = FeatureStream(config).stream_episode(frames)
    np.testing.assert_allclose(torch_values.numpy(), values, atol=1e-12)
    np.testing.assert_allclose(stream_values, values, atol=1e-12)
    np.testing.assert_array_equal(torch_fill.numpy(), fill)
    np.testing.assert_array_equal(stream_fill, fill)


def test_gradient_reversal():
    judge = DriverJudge(3, {"lambda": 0.1, "hidden": None, "classes": 2})
    features = torch.ones((1, 2, 3), requires_grad=True)
    ordinary_score = judge.network(features).square().sum()
    reversed_score = judge(features).square().sum()
    inputs = (features, *judge.parameters())
    ordinary, reversed_gradients = (
        torch.autograd.grad(score, inputs) for score in (ordinary_score, reversed_score)
    )
    torch.testing.assert_close(reversed_gradients[0], -0.1 * ordinary[0])
    for expected, actual in zip(ordinary[1:], reversed_gradients[1:], strict=True):
        torch.testing.assert_close(actual, expected)
    assert judge.network[0].out_features == 3


def test_sigma_floor():
    names = ["grip", "slope", "tick_s", "contact_FL"]
    model = tiny_model("tcn")
    with torch.no_grad():
        model.heads.lin.weight.zero_()
        model.heads.lin.bias.fill_(-15.0)
    inputs = torch.zeros((1, 1, 3))
    reference = resolved_sigma_floors(names, None)
    changed = resolved_sigma_floors(names, {"tick_s": 0.0001})
    object.__setattr__(model.config, "sigma_floor", reference)
    before = to_units(model, model(None, inputs))["sigma"]
    object.__setattr__(model.config, "sigma_floor", changed)
    after = to_units(model, model(None, inputs))["sigma"]
    assert torch.equal(before[..., :2], after[..., :2])
    torch.testing.assert_close(after[..., 2], torch.full((1, 1), 0.0001))


def test_locked_dropout():
    model = tiny_model("tcn", trunk_dropout=0.1)
    inputs = torch.zeros((2, 8, 3))
    features_by_call = []
    handle = model.heads.register_forward_pre_hook(
        lambda _head, arguments: features_by_call.append(arguments[0].detach())
    )
    try:
        with torch.no_grad():
            model.trunk = lambda channels: torch.ones((*channels.shape[:2], model.trunk_width))
            model(None, inputs)
            mask = features_by_call[-1][:, :1]
            assert (mask == 0).any() and (mask > 1).any()
            assert torch.equal(features_by_call[-1], mask.expand_as(features_by_call[-1]))
            model.eval()
            model(None, inputs)
            torch.testing.assert_close(features_by_call[-1], torch.ones_like(features_by_call[-1]))
    finally:
        handle.remove()


def test_all_switches_chunk_parity():
    model = tiny_model(
        "tcn_store",
        store_leak_s=12.0,
        store_surprise_k=3.0,
        store_fast_s=2.0,
        store_per_constant=True,
        head_names=["grip", "slope", "tick_s", "contact_FL"],
        age_mode="capped_12s",
        trunk_dropout=0.1,
        driver_adversary={"lambda": 0.1, "hidden": None, "classes": 2},
    )
    object.__setattr__(model.config, "sigma_floor", [0.01, 0.01, 0.0001])
    inputs = torch.randn((2, 17, 3))
    periods_s = torch.linspace(0.014, 0.026, 17).expand(2, -1)
    rng_before_mask = torch.random.get_rng_state()
    mask = model.dropout_mask(2, inputs)
    torch.random.set_rng_state(rng_before_mask)
    expected = model(None, inputs, periods_s=periods_s)
    state = model.zero_state(2, inputs)
    parts = []
    for start, end in ((0, 3), (3, 8), (8, 17)):
        clock = ChunkClock(start, periods_s=periods_s[:, start:end], dropout_mask=mask)
        outputs, _, state = model.forward_chunk(inputs[:, start:end], state, clock)
        parts.append(outputs)
    for name, output in expected.items():
        torch.testing.assert_close(
            torch.cat([part[name] for part in parts], 1), output, atol=3e-6, rtol=1e-5
        )
    model.eval()
    assert "driver_logits" not in model(None, inputs, periods_s=periods_s)


def run():
    """Return the CPU checks in the shared suite's result format."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)  # restored after: thread count changes float sums in later suites
    try:
        return _run_checks()
    finally:
        torch.set_num_threads(previous_threads)


def _run_checks():
    results = []
    for check in (
        test_switches_off,
        test_leak_and_ground_scope,
        test_lru_cap,
        test_surprise,
        test_fast_and_slow,
        test_store_routing,
        test_physics_inputs,
        test_gradient_reversal,
        test_sigma_floor,
        test_locked_dropout,
        test_all_switches_chunk_parity,
    ):
        try:
            check()
            results.append((check.__name__, "pass", ""))
        except Exception:
            results.append((check.__name__, "FAIL", traceback.format_exc()))
    return results


if __name__ == "__main__":
    checks = run()
    for name, status, note in checks:
        print(f"[{status}] {name}" + (f"\n{note}" if note else ""))
    raise SystemExit(any(status == "FAIL" for _, status, _ in checks))
