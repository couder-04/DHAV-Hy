"""Runs out of GPU memory on purpose, to check the runner reports it. ONLY for an empty MIG slice:
anywhere else this would take memory from other people's jobs. A slice can hold programs started
outside SLURM, so it checks that the slice is really empty and refuses if not."""
import os

import torch

assert os.environ.get("XTERRA_ALLOW_OOM") == "1", "refusing: run this only in an isolated MIG slice"
assert "MIG" in torch.cuda.get_device_name(0), "refusing: this GPU is not a MIG slice"
free, total = torch.cuda.mem_get_info(0)
assert free > 0.95 * total, f"refusing: another program is using this slice ({free / 2**30:.1f} of {total / 2**30:.1f} GiB free)"
held = []
while True:
    held.append(torch.zeros((1024 ** 3) // 4, dtype=torch.float32, device="cuda"))
    print("holding", len(held), "GiB", flush=True)
