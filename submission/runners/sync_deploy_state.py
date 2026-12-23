"""Writes the ``policy_state`` block of ``deploy.yaml`` from the exported policy itself.

The export copies ``deploy.yaml`` from the composite source, whose ``policy_state`` block
describes that older file. This module replaces the tensor counts and the supervisor
values in that block with the ones stored in ``final.pt``; every other line of the file
is kept as it is.

Usage as a script::

    python runners/sync_deploy_state.py final.pt deploy.yaml
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from verify_rebuild import scalar_settings  # noqa: E402  (needs the sys.path entry above)

SUPERVISOR_INDENT = "    "


def format_value(value: object) -> str:
    """Formats a setting the way the existing block writes it (floats with a decimal point)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def sync_deploy_state(policy_path: Path, deploy_path: Path) -> int:
    """Rewrites the ``policy_state`` block of a deploy file from a TorchScript policy.

    Args:
        policy_path: Exported TorchScript policy.
        deploy_path: Deploy file to update in place.

    Returns:
        Number of supervisor settings written.
    """
    policy = torch.jit.load(str(policy_path), map_location="cpu")
    tensors = list(policy.parameters()) + list(policy.buffers())
    buffer_elements = sum(buffer.numel() for buffer in policy.buffers())
    settings = {
        name: policy._c.getattr(name)
        for name in sorted(scalar_settings(str(policy_path)))
        if policy._c.hasattr(name)
    }

    lines = deploy_path.read_text().splitlines()
    block_start = lines.index("policy_state:")
    supervisor_start = lines.index("  supervisor:", block_start)
    supervisor_end = supervisor_start + 1
    while supervisor_end < len(lines) and lines[supervisor_end].startswith(SUPERVISOR_INDENT):
        supervisor_end += 1

    header = []
    for line in lines[block_start + 1 : supervisor_start]:
        if line.startswith("  num_buffers:"):
            line = f"  num_buffers: {len(list(policy.buffers()))}"
        elif line.startswith("  state_size:"):
            line = f"  state_size: {buffer_elements}"
        header.append(line)
    header.append(f"  num_tensors: {len(tensors)}")

    supervisor = [f"{SUPERVISOR_INDENT}{name}: {format_value(value)}" for name, value in settings.items()]
    new_lines = lines[: block_start + 1] + header + lines[supervisor_start : supervisor_start + 1]
    new_lines += supervisor + lines[supervisor_end:]
    deploy_path.write_text("\n".join(new_lines) + "\n")
    return len(settings)


if __name__ == "__main__":
    written_count = sync_deploy_state(Path(sys.argv[1]), Path(sys.argv[2]))
    print(f"[deploy] wrote {written_count} supervisor settings into {sys.argv[2]}", flush=True)
