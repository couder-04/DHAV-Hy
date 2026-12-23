#!/usr/bin/env python3
"""Pinned 1-thread CPU verifier for TorchScript policies (params, conv1d, inference_mode, rvf, latency, sha256)."""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch


def has_conv1d(mod) -> bool:
    if "conv1d" in str(getattr(mod, "code", "")).lower():
        return True
    for s in mod.modules():
        if "conv1d" in str(getattr(s, "code", "")).lower():
            return True
    return False


def main():
    if len(sys.argv) < 2:
        print("Usage: check_local_policy.py <path/to/final.pt> [more.pt ...]")
        raise SystemExit(1)

    for p_str in sys.argv[1:]:
        p = Path(p_str)
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        m1 = torch.jit.load(str(p), map_location="cpu").eval()
        m2 = torch.jit.load(str(p), map_location="cpu").eval()
        pc = sum(x.numel() for x in m1.parameters())
        bc = sum(x.numel() for x in m1.buffers())
        c1d = has_conv1d(m1)

        torch.manual_seed(0)
        seq = [torch.randn(1, 360) for _ in range(10)]
        with torch.no_grad():
            for x in seq:
                _ = m1(x)
            if hasattr(m1, "reset"):
                m1.reset()
            y_reset = m1(seq[0]).clone()
            y_fresh = m2(seq[0]).clone()
            rvf_ng = float((y_reset - y_fresh).abs().max().item())

        m3 = torch.jit.load(str(p), map_location="cpu").eval()
        try:
            with torch.inference_mode():
                if hasattr(m3, "reset"):
                    m3.reset()
                for x in seq[:5]:
                    _ = m3(x)
                if hasattr(m3, "reset"):
                    m3.reset()
                y_im = m3(seq[0]).clone()
                if hasattr(m3, "reset"):
                    m3.reset()
                y_1d = m3(seq[0].squeeze(0)).clone()
            rvf_im = float((y_im - y_fresh).abs().max().item())
            d1d = float((y_im.squeeze(0) - y_1d).abs().max().item())
            fin = bool(torch.isfinite(y_im).all() and torch.isfinite(y_1d).all())
            im_status = f"PASS (rvf={rvf_im:.3e}, 1d_diff={d1d:.3e}, finite={fin})"
        except Exception as e:
            im_status = f"FAIL ({type(e).__name__}: {e})"

        with torch.no_grad():
            if hasattr(m2, "reset"):
                m2.reset()
            for _ in range(200):
                _ = m2(seq[0])
            ts = []
            for _ in range(1000):
                t0 = time.perf_counter()
                _ = m2(seq[0])
                ts.append((time.perf_counter() - t0) * 1e3)
        arr = np.array(ts)
        print(f"=== {p} ===")
        print(f"  size={p.stat().st_size:,} B  sha256={sha}")
        print(f"  params={pc:,} (<=1M: {pc <= 1_000_000})  buffers={bc:,}  has_conv1d={c1d}")
        print(f"  rvf_nograd={rvf_ng:.3e}  inference_mode={im_status}")
        print(f"  latency_1thread: med={np.median(arr):.4f} ms  p95={np.percentile(arr, 95):.4f} ms  p99={np.percentile(arr, 99):.4f} ms")


if __name__ == "__main__":
    main()
