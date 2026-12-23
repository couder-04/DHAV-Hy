"""Verify the shipped policy and exercise both exported interfaces."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json

import torch


def main() -> None:
    policy_dir = Path(__file__).resolve().parent / "policy"
    manifest = json.loads((policy_dir / "BUILD.json").read_text())
    for name, expected in manifest["exports"].items():
        with (policy_dir / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise RuntimeError(f"Checksum mismatch for {name}")

    torch.set_num_threads(1)
    policy = torch.jit.load(str(policy_dir / "final.pt"), map_location="cpu").eval()
    with torch.inference_mode():
        history = torch.zeros(1, 600)
        action = policy(history)
        assert action.shape == (1, 16) and torch.isfinite(action).all()
        history[0, 0] = float("nan")
        assert torch.count_nonzero(policy(history)) == 0
        output = policy.diagnose(torch.zeros(1, 50, 60))
        shapes = {
            "claude_mean": (1, 5),
            "claude_member_spread": (1, 5),
            "claude_grip_lower": (1,),
            "agy_torque_headroom_mean": (1,),
        }
        assert output.keys() == shapes.keys()
        for key, shape in shapes.items():
            assert output[key].shape == shape and torch.isfinite(output[key]).all(), key
    print("Policy and config checksums, action and diagnostics interfaces passed.")


if __name__ == "__main__":
    main()
