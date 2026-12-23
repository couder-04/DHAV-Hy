"""Export checks: scripted file equals eager, and CPU latency at 1 thread, batch 1 (G13)."""

import time

import numpy as np
import torch
from torch import Tensor, nn


def observation_sequence(tick_count: int, width: int, seed: int) -> list[Tensor]:
    """Return ``tick_count`` float32 (1, width) observations with plausible magnitudes."""
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn(1, width, generator=generator) * 0.5 for _ in range(tick_count)]


def run_sequence(policy: nn.Module, observations: list[Tensor]) -> Tensor:
    """Reset, then return float32 (tick_count, 16) actions for the observation sequence."""
    policy.reset()
    with torch.no_grad():
        return torch.cat([policy(observation) for observation in observations])


def assert_scripted_equals_eager(
    eager: nn.Module, loaded: nn.Module, observations: list[Tensor]
) -> float:
    """Raise unless the loaded file reproduces the eager actions; return the max abs gap."""
    eager_actions = run_sequence(eager, observations)
    loaded_actions = run_sequence(loaded, observations)
    torch.testing.assert_close(loaded_actions, eager_actions)
    return float((loaded_actions - eager_actions).abs().max())


def measure_latency_ms(policy: nn.Module, observation: Tensor, call_count: int) -> dict[str, float]:
    """Return median and p99 latency (ms) of ``call_count`` calls on 1 CPU thread, batch 1."""
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        policy.reset()
        durations_ms = []
        with torch.no_grad():
            for _ in range(call_count):
                started_s = time.perf_counter()
                policy(observation)
                durations_ms.append((time.perf_counter() - started_s) * 1000.0)
    finally:
        torch.set_num_threads(previous_threads)
    return {
        "median_ms": float(np.median(durations_ms)),
        "p99_ms": float(np.percentile(durations_ms, 99)),
        "call_count": call_count,
    }
