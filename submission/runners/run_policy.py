"""Minimal inference loop for the submitted DHAV-Hy policy (``final.pt``).

The checkpoint is a self-contained TorchScript module: the supervisor and all
expert networks (ROLL / MID / HIGH / CLIMB) are compiled into it, so no extra
code is needed to load it. It consumes the 360-dimensional observation history
described in ``deploy.yaml`` and returns 16 joint targets per 50 Hz tick
(12 leg position targets, 4 wheel velocity targets).

Example:
    python runners/run_policy.py --policy final.pt --ticks 500
"""

from __future__ import annotations

import argparse
import time

import torch

OBS_DIM = 360
ACT_DIM = 16


def load_policy(path: str) -> torch.jit.ScriptModule:
    """Loads the TorchScript policy and resets its internal state.

    Args:
        path: Path to ``final.pt``.

    Returns:
        The loaded policy module in eval mode.
    """
    policy = torch.jit.load(path, map_location="cpu")
    policy.eval()
    if hasattr(policy, "reset"):
        policy.reset()
    return policy


def run(policy: torch.jit.ScriptModule, ticks: int, cmd_vx: float) -> float:
    """Runs the policy on a zero observation with a forward command.

    Args:
        policy: Loaded policy module.
        ticks: Number of 50 Hz control ticks to run.
        cmd_vx: Forward velocity command written into the newest frame.

    Returns:
        Mean wall-clock inference time per tick in milliseconds.
    """
    obs = torch.zeros(1, OBS_DIM)
    obs[0, 0] = cmd_vx
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(ticks):
            action = policy(obs)
            if action.shape[-1] != ACT_DIM:
                raise RuntimeError(f"expected {ACT_DIM} actions, got {tuple(action.shape)}")
    return 1000.0 * (time.perf_counter() - start) / max(1, ticks)


def main() -> None:
    """Parses arguments, runs the loop and prints the timing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default="final.pt")
    parser.add_argument("--ticks", type=int, default=500)
    parser.add_argument("--cmd_vx", type=float, default=0.0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ms = run(load_policy(args.policy), args.ticks, args.cmd_vx)
    print(f"{args.ticks} ticks, mean {ms:.3f} ms/tick (1 thread), output dim {ACT_DIM}")


if __name__ == "__main__":
    main()
