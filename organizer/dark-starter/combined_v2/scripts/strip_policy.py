"""Strip TorchScript debug pickle files (*.debug_pkl) from an exported .pt archive.

Removes embedded source file paths from the serialized TorchScript zip while
preserving all weights and IR code intact, then verifies bit-identical outputs.

    python strip_policy.py IN.pt OUT.pt
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

import torch


def strip_debug_info(src: str | Path, dst: str | Path, obs_dim: int = 600, steps: int = 5) -> None:
    """Copy TorchScript archive `src` to `dst` without `*.debug_pkl` entries and verify outputs."""
    src_p, dst_p = Path(src), Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=str(dst_p.parent), suffix=".pt", delete=False) as tf:
        tmp_p = Path(tf.name)
    try:
        with zipfile.ZipFile(src_p, "r") as zin, zipfile.ZipFile(tmp_p, "w", compression=zipfile.ZIP_STORED) as zout:
            for item in zin.infolist():
                if item.filename.endswith(".debug_pkl"):
                    continue
                zout.writestr(item, zin.read(item.filename))
        m_orig = torch.jit.load(str(src_p), map_location="cpu").eval()
        m_clean = torch.jit.load(str(tmp_p), map_location="cpu").eval()
        torch.manual_seed(0)
        with torch.no_grad():
            for _ in range(steps):
                x = torch.randn(1, obs_dim)
                y1, y2 = m_orig(x), m_clean(x)
                if not torch.equal(y1, y2):
                    raise RuntimeError(f"Stripped policy output mismatch: max diff {(y1 - y2).abs().max().item()}")
        shutil.move(str(tmp_p), str(dst_p))
    finally:
        if tmp_p.exists():
            tmp_p.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", help="Input TorchScript .pt")
    ap.add_argument("dst", help="Output stripped TorchScript .pt")
    ap.add_argument("--obs-dim", type=int, default=600)
    args = ap.parse_args()
    strip_debug_info(args.src, args.dst, obs_dim=args.obs_dim)
    print(f"wrote clean TorchScript: {args.dst}")


if __name__ == "__main__":
    main()
