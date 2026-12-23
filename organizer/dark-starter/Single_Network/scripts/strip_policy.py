"""Strip debug metadata from a TorchScript policy archive and export bit-identical state_dict weights.

Usage:
    python strip_policy.py <input.pt> <out_final.pt> <out_weights.pt>
"""
from __future__ import annotations

import hashlib
import os
import sys
import zipfile
from pathlib import Path

import torch


def strip_torchscript(src: Path, dst: Path) -> None:
    tmp = dst.with_suffix(".pt.tmp")
    with zipfile.ZipFile(src, "r") as zin, zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as zout:
        for info in zin.infolist():
            if info.filename.endswith(".debug_pkl"):
                continue
            data = zin.read(info.filename)
            zi = zipfile.ZipInfo(info.filename, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zout.writestr(zi, data)
    os.replace(tmp, dst)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    if len(sys.argv) != 4:
        print("Usage: python strip_policy.py <input.pt> <out_final.pt> <out_weights.pt>")
        sys.exit(2)
    src, dst_pt, dst_w = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    dst_pt.parent.mkdir(parents=True, exist_ok=True)

    strip_torchscript(src, dst_pt)

    m_orig = torch.jit.load(str(src), map_location="cpu").eval()
    m_strip = torch.jit.load(str(dst_pt), map_location="cpu").eval()
    sd = m_strip.state_dict()
    torch.save(sd, str(dst_w))

    # Bit-identical parity check
    x = torch.randn(16, 600)
    with torch.no_grad():
        y0 = m_orig(x)
        y1 = m_strip(x)
        diff = float((y0 - y1).abs().max())
        assert diff == 0.0, f"Strip parity mismatch: {diff}"

    # Verify state_dict reloads cleanly
    sd_loaded = torch.load(str(dst_w), map_location="cpu", weights_only=True)
    assert len(sd_loaded) == len(sd), "state_dict tensor count mismatch"

    print(f"final.pt         : {dst_pt.stat().st_size:,} bytes | sha256={sha256_file(dst_pt)}")
    print(f"final_weights.pt : {dst_w.stat().st_size:,} bytes | tensors={len(sd_loaded)} | sha256={sha256_file(dst_w)}")
    print(f"parity max_diff  : {diff:.1e} (PASS)")


if __name__ == "__main__":
    main()
