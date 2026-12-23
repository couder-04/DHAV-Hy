"""W2 surprise reset (D34): the fixed test and the fused fast path against the per-tick loop."""

import traceback

import torch

from deep.s2.networks.store_updates import (
    StoreUpdates,
    SurpriseTest,
    evidence_sums,
    surprise_mask,
)
from deep.s2.networks.surprise_check import check_inputs, compare


def test_fused_equals_loop():
    inputs = check_inputs(3, 400, 4, "cpu")
    for rule in ("round2", "fixed"):
        record = compare(SurpriseTest(3.0, rule), inputs)
        assert record["is_equal"] and record["mask_flips"] == 0, record


def test_fused_carries_state_across_chunks():
    weight, reading, keep, precision, weighted_sum = check_inputs(2, 300, 3, "cpu")
    settings = StoreUpdates(surprise_k=3.0, surprise_rule="fixed")
    fused = StoreUpdates(surprise_k=3.0, surprise_rule="fixed", is_surprise_fused=True)
    state = (precision, weighted_sum)
    whole = evidence_sums(weight, reading, state, None, settings)
    first = evidence_sums(weight[:, :150], reading[:, :150], state, None, fused)
    second = evidence_sums(
        weight[:, 150:], reading[:, 150:], (first[0][:, -1], first[1][:, -1]), None, fused
    )
    for part, joined in zip((first, second), (slice(0, 150), slice(150, 300)), strict=True):
        for values, expected in zip(part, whole, strict=True):
            scale = expected[:, joined].abs().amax(1, keepdim=True)
            assert ((values - expected[:, joined]).abs() / scale).max() < 1e-5


def test_fixed_rule_fires_on_a_jump_only():
    tick_count = 200
    weight = torch.ones(1, tick_count, 1)
    reading = torch.zeros(1, tick_count, 1)
    reading[0, 100:, 0] = 10.0  # a jump of 10 sigma of one reading
    reading[0, 1:100:7, 0] = 2.5  # inside 3 sqrt(1/w + 1/P) for P >= 1
    keep = torch.ones_like(weight)
    state = (torch.ones(1, 1), torch.zeros(1, 1))
    mask = surprise_mask(weight, reading, keep, state, SurpriseTest(3.0, "fixed"))
    assert not mask[0, :100].any() and bool(mask[0, 100, 0])


def test_borderline_reading_matches_the_loop():
    """Review case (29 Nov): a reading on the float32 threshold gets the loop's decision."""
    from deep.s2.networks.store_updates import fused_surprise_sums, surprise_sums  # noqa: PLC0415

    weight = torch.ones(1, 1, 1)
    reading = torch.full((1, 1, 1), 3.6742348670959473)
    keep = torch.ones_like(weight)
    state = (torch.full((1, 1), 2.0), torch.zeros(1, 1))
    test = SurpriseTest(3.0, "fixed")
    loop = surprise_sums(weight, reading, keep, state, test)
    fused = fused_surprise_sums(weight, reading, keep, state, test)
    assert torch.equal(loop[0], fused[0]) and torch.equal(loop[1], fused[1]), (loop, fused)


def test_defaults_unchanged():
    settings = StoreUpdates.from_options({"store_surprise_k": 3.0}, [])
    assert settings.surprise_rule == "round2" and not settings.is_surprise_fused
    for bad in ({"store_surprise_rule": "other"}, {"store_surprise_fused": 1}):
        try:
            StoreUpdates.from_options(bad, [])
        except ValueError:
            continue
        raise AssertionError(bad)


def run(_out=None):
    results = []
    for check in (
        test_fused_equals_loop,
        test_fused_carries_state_across_chunks,
        test_fixed_rule_fires_on_a_jump_only,
        test_borderline_reading_matches_the_loop,
        test_defaults_unchanged,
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
