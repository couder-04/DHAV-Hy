"""Checks that a rebuilt policy checkpoint is equivalent to ``final.pt``.

Three checks are run on the two TorchScript modules:

1. Every tensor in the state dict (network weights and buffers) is identical.
2. Every scalar supervisor setting present in both modules has the same
   value. Settings that exist only in the rebuild (features added to the
   builder after ``final.pt`` was exported) are listed with their values.
3. Both policies are fed the same pseudo-random observation stream, with the
   forward command ramped from 0 to 11 m/s, and the largest absolute action
   difference is reported.

The script exits with status 1 if check 1 or 2 fails or if any action differs.

Example:
    python runners/verify_rebuild.py final.pt rebuilt/final.pt
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile

import numpy as np
import torch

OBS_DIM = 360
_SETTING = re.compile(r"^  (\w+) : (float|int|bool)\s*$")


def scalar_settings(path: str) -> set[str]:
    """Returns the names of scalar attributes declared in a TorchScript file.

    Names declared by any class in the archive are returned; callers keep
    the ones that exist on the top-level module.

    Args:
        path: Path to a TorchScript checkpoint.

    Returns:
        Names of the ``float``, ``int`` and ``bool`` module attributes.
    """
    names = set()
    with zipfile.ZipFile(path) as archive:
        for member in archive.namelist():
            if "/code/__torch__/" in member and member.endswith(".py"):
                text = archive.read(member).decode()
                for line in text.splitlines():
                    match = _SETTING.match(line)
                    if match:
                        names.add(match.group(1))
    return names


def max_action_diff(
    pol_a: torch.jit.ScriptModule,
    pol_b: torch.jit.ScriptModule,
    ticks: int,
    seed: int,
) -> float:
    """Returns the largest absolute action difference between two policies.

    Args:
        pol_a: First policy.
        pol_b: Second policy.
        ticks: Number of control ticks to compare.
        seed: Seed of the observation stream.

    Returns:
        Maximum absolute difference over all ticks and action dimensions.
    """
    pol_a.reset()
    pol_b.reset()
    rng = np.random.default_rng(seed)
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    cmd = 0.0
    worst = 0.0
    with torch.no_grad():
        for _ in range(ticks):
            noise = 0.05 * rng.standard_normal(OBS_DIM)
            obs = (0.9 * obs + noise).astype(np.float32)
            cmd = min(11.0, cmd + 0.01)
            obs[0] = cmd
            x = torch.from_numpy(obs).unsqueeze(0)
            diff = float((pol_a(x) - pol_b(x)).abs().max())
            worst = max(worst, diff)
    return worst


def main() -> None:
    """Runs the three checks and prints a report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", help="reference checkpoint (final.pt)")
    parser.add_argument("b", help="rebuilt checkpoint")
    parser.add_argument("--ticks", type=int, default=2000)
    args = parser.parse_args()
    pol_a = torch.jit.load(args.a, map_location="cpu")
    pol_b = torch.jit.load(args.b, map_location="cpu")
    ok = True

    sd_a, sd_b = pol_a.state_dict(), pol_b.state_dict()
    same_keys = sd_a.keys() == sd_b.keys()
    differing = [
        k for k in sd_a if k in sd_b and not torch.equal(sd_a[k], sd_b[k])
    ]
    print(
        f"state dict: {len(sd_a)} tensors, same keys: {same_keys},"
        f" differing tensors: {differing[:5]}"
    )
    ok &= same_keys and not differing

    names_a = {k for k in scalar_settings(args.a) if pol_a._c.hasattr(k)}
    names_b = {k for k in scalar_settings(args.b) if pol_b._c.hasattr(k)}
    common = sorted(names_a & names_b)
    changed = [k for k in common if pol_a._c.getattr(k) != pol_b._c.getattr(k)]
    only_b = {k: pol_b._c.getattr(k) for k in sorted(names_b - names_a)}
    only_a = sorted(names_a - names_b)
    print(f"settings: {len(common)} compared, differing: {changed}")
    print(f"settings only in rebuild: {only_b}")
    print(f"settings only in reference: {only_a}")
    ok &= not changed and not only_a

    for seed in (0, 1):
        diff = max_action_diff(pol_a, pol_b, args.ticks, seed)
        print(
            f"seed {seed}: max |action diff| over {args.ticks} ticks = {diff}"
        )
        ok &= diff == 0.0
    print("EQUIVALENT" if ok else "NOT EQUIVALENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
