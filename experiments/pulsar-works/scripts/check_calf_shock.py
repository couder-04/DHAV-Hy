#!/usr/bin/env python3
"""Measure calf mechanical-stop outward impact velocity, kinetic energy, and estimated 3 ms bumper shock from smoke_traces/*.npz."""
import sys
from pathlib import Path
import numpy as np

M_CC = 0.05766
CALF_IDX = [2, 6, 10, 14]
STALL_KNEE_NM = 77.42


def inspect_dir(trace_dir: Path, label: str = ""):
    files = sorted(trace_dir.glob("*.npz"))
    if not files:
        print(f"{label or trace_dir}: no .npz files found")
        return
    max_dq = 0.0
    max_ek = 0.0
    n_tot = 0
    n_hi = 0
    for f in files:
        tr = np.load(f)
        q = tr["q"][:, CALF_IDX]
        dq = tr["dq"][:, CALF_IDX]
        hit = (q >= -0.88) & (dq > 0.0)
        if hit.any():
            dqs = dq[hit]
            n_tot += int(hit.sum())
            n_hi += int((dqs >= 4.0).sum())
            mdq = float(dqs.max())
            if mdq > max_dq:
                max_dq = mdq
                max_ek = 0.5 * M_CC * mdq * mdq
    tau_3ms = (np.pi / 2.0) * M_CC * max_dq / 0.003
    print(
        f"{(label or trace_dir.parent.name):22s}: outward_stop_ticks={n_tot:4d}  "
        f"hard_slams(dq>=4)={n_hi:3d}  max_impact_dq={max_dq:5.2f} rad/s  "
        f"max_Ek={max_ek:5.2f} J  est_3ms_shock={tau_3ms:5.1f} N.m ({tau_3ms / STALL_KNEE_NM:.2f}x stall)"
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: check_calf_shock.py <smoke_traces_dir> [...]")
        raise SystemExit(1)
    for d in sys.argv[1:]:
        inspect_dir(Path(d))
