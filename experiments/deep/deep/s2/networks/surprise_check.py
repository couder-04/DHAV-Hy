"""Check the fused W2 surprise sums against the per-tick loop on one device (round 3 pre-flight).

usage: python -m deep.s2.networks.surprise_check [--device cuda] [--episodes 8] [--ticks 3000]
Prints JSON and exits 1 unless (a) the reset masks of the fused scan and the float32 loop are
identical and (b) the fused precision, weighted sum and gradients are within 1e-5 of a float64 run
of the loop, measured against each (episode, store)'s largest value. Both float32 paths are sums
of up to 3,000 ticks added in a different order, so neither is exact; the JSON gives both errors.
"""

import argparse
import json
import sys
import time

import torch

from deep.s2.networks.store_updates import (
    SurpriseTest,
    fused_surprise_sums,
    surprise_mask,
    surprise_sums,
)

TOLERANCE = 1e-5  # of each (episode, store) series' scale; float32 roundoff over 3,000 ticks


def check_inputs(
    episode_count: int, tick_count: int, store_count: int, device: str
) -> tuple[torch.Tensor, ...]:
    """Return positive weights, step-changing readings, keeps (episode, tick, store) and a state."""
    generator = torch.Generator().manual_seed(0)
    shape = (episode_count, tick_count, store_count)
    weight = torch.rand(shape, generator=generator) * 2 + 0.05
    level = torch.randn(episode_count, 1, store_count, generator=generator)
    jumps = (
        (torch.rand(shape, generator=generator) < 0.002).float()
        * 4
        * torch.randn(shape, generator=generator)
    )
    reading = level + jumps.cumsum(1) + torch.randn(shape, generator=generator) / weight.sqrt()
    keep = torch.full(shape, 0.999)
    state = (torch.ones(episode_count, store_count), torch.zeros(episode_count, store_count))
    tensors = (weight, reading, keep, *state)
    return tuple(tensor.to(device) for tensor in tensors)


def _timed(function) -> tuple[tuple[torch.Tensor, torch.Tensor], float]:  # noqa: ANN001
    start_s = time.perf_counter()
    result = function()
    if result[0].is_cuda:
        torch.cuda.synchronize()
    return result, 1000 * (time.perf_counter() - start_s)


def _scaled_error(truth: torch.Tensor, values: torch.Tensor) -> float:
    """Return max |values - truth| / max over ticks of |truth|, per (episode, store) series."""
    truth, values = truth.detach().double(), values.detach().double()
    scale = truth.abs().amax(1, keepdim=True).clamp_min(1e-12) if truth.dim() == 3 else 1.0
    return float(((values - truth).abs() / scale).max())


def _run_loop(test: SurpriseTest, inputs: tuple[torch.Tensor, ...], dtype: torch.dtype) -> tuple:
    weight, reading, keep, precision, weighted_sum = (value.to(dtype) for value in inputs)
    weight, reading = weight.requires_grad_(), reading.requires_grad_()
    sums, loop_ms = _timed(
        lambda: surprise_sums(weight, reading, keep, (precision, weighted_sum), test)
    )
    gradients = torch.autograd.grad(sums[0].sum() + sums[1].sum(), (weight, reading))
    return sums, gradients, loop_ms


def compare(test: SurpriseTest, inputs: tuple[torch.Tensor, ...]) -> dict:
    """Return the comparison record of the loop (float32, float64) and the fused path."""
    truth, truth_gradients, _ = _run_loop(test, inputs, torch.float64)
    loop, loop_gradients, loop_ms = _run_loop(test, inputs, torch.float32)
    weight, reading, keep, precision, weighted_sum = inputs
    weight, reading = weight.clone().requires_grad_(), reading.clone().requires_grad_()
    state = (precision, weighted_sum)
    fused, fused_ms = _timed(lambda: fused_surprise_sums(weight, reading, keep, state, test))
    fused_gradients = torch.autograd.grad(fused[0].sum() + fused[1].sum(), (weight, reading))
    mask_flips = int(
        (surprise_mask(weight, reading, keep, state, test) != _loop_mask(test, inputs)).sum()
    )
    truths = (*truth, *truth_gradients)
    loop_errors = [
        _scaled_error(expected, actual)
        for expected, actual in zip(truths, (*loop, *loop_gradients), strict=True)
    ]
    fused_errors = [
        _scaled_error(expected, actual)
        for expected, actual in zip(truths, (*fused, *fused_gradients), strict=True)
    ]
    return dict(
        rule=test.rule,
        mask_flips=mask_flips,
        loop_errors=[f"{error:.2e}" for error in loop_errors],
        fused_errors=[f"{error:.2e}" for error in fused_errors],
        loop_ms=round(loop_ms, 1),
        fused_ms=round(fused_ms, 1),
        is_equal=mask_flips == 0 and max(fused_errors) <= TOLERANCE,
    )


def _loop_mask(test: SurpriseTest, inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Return the float32 loop's reset mask, read back from its precision steps."""
    weight, reading, keep, precision, _ = inputs
    sums = surprise_sums(weight, reading, keep, inputs[3:], test)
    previous = torch.cat([precision.unsqueeze(1), sums[0][:, :-1]], 1)
    carry = (sums[0] - weight) / previous.clamp_min(torch.finfo(previous.dtype).tiny)
    return (carry / keep) < 0.5


def main(argv: list[str] | None = None) -> int:
    """Compare both rules; exit 1 on any difference above the tolerance."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--ticks", type=int, default=3000)
    parser.add_argument("--stores", type=int, default=12)
    arguments = parser.parse_args(argv)
    inputs = check_inputs(arguments.episodes, arguments.ticks, arguments.stores, arguments.device)
    records = [compare(SurpriseTest(3.0, rule), inputs) for rule in ("round2", "fixed")]
    print(json.dumps(dict(device=arguments.device, records=records)))
    return 0 if all(record["is_equal"] for record in records) else 1


if __name__ == "__main__":
    sys.exit(main())
