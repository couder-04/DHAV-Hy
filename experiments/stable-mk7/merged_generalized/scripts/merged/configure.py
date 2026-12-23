"""Edit an exported MK9 merged policy (router) in place of retraining.

    python merged/configure.py IN.pt OUT.pt --show
    python merged/configure.py IN.pt OUT.pt --profile measured --latency_ms 22     # real hardware -> both networks
    python merged/configure.py IN.pt OUT.pt --sprint off                           # base only (the sprint never arms)
    python merged/configure.py IN.pt OUT.pt --set REQ_V=3.5 ARM_V=2.6               # router tunables by name

The hardware descriptor is written into the base and the sprint network (same meaning as mk9/set_hardware.py; values
outside the trained ranges are refused). Router tunables are listed by --show.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mk9"))

NAMES = ["REQ_V", "HYST", "ARM_V", "ARM_STEPS", "ARM_GYRO", "ARM_TILT", "BLEND_STEPS", "ENGAGE_STEPS", "ENGAGED_V", "BRAKE",
         "HANDOFF_V", "COOLDOWN_STEPS", "ABORT_TILT", "SPRINT_CMD", "ENABLED", "LAT_CMD", "TURN_CMD", "BASE_CAP", "HB_CMD",
         "HB_TIMEOUT", "COOL_OK", "HEAD_K", "HEAD_MAX", "TRACK", "TRACK_MIN", "PL_MAX", "PL_ALPHA",
         "HEAD_KI", "LINE_L", "VY_ALPHA", "HEAD_IMAX", "WHEEL_STEER",
         "LEAD_CTRL", "LEAD_Y", "LEAD_DWELL", "LEAD_TILT", "BETA_W",
         "HEAD_KD", "KD_ALPHA"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--latency_ms", type=float, default=None)
    ap.add_argument("--unknown", action="store_true", help="hardware descriptor back to unknown (zeros)")
    ap.add_argument("--sprint", choices=["on", "off"], default=None)
    ap.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE")
    a = ap.parse_args()
    m = torch.jit.load(a.src, map_location="cpu")
    n_p = m.p.numel()                                         # merged_v3 was exported before HEAD_KD / KD_ALPHA (37 params)
    assert n_p in (len(NAMES), len(NAMES) - 2), "not an MK9 merged policy (router)"
    nets = {"base": m.base, "sprint": m.sprint.inner}
    if a.profile:
        if a.latency_ms is None:
            raise SystemExit("--latency_ms is required with --profile (measure it on the robot)")
        from set_hardware import descriptor
        desc, hw = descriptor(a.profile, a.latency_ms)
        for n in nets.values():
            n.hw.copy_(torch.tensor(desc, dtype=torch.float32))
        print(f"descriptor from {a.profile} ({hw}) -> both networks")
    if a.unknown:
        for n in nets.values():
            n.hw.zero_()
        print("descriptor: unknown (zeros) in both networks")
    if a.sprint:
        m.p[NAMES.index("ENABLED")] = 1.0 if a.sprint == "on" else 0.0
        print("sprint", a.sprint)
    for kv in a.set:
        k, v = kv.split("=")
        assert NAMES.index(k) < n_p, f"{k} does not exist in this (older) export"
        m.p[NAMES.index(k)] = float(v)
        print(f"{k} = {float(v)}")
    if a.show or not (a.profile or a.unknown or a.sprint or a.set):
        for i, n in enumerate(NAMES[:n_p]):
            print(f"  {n:15s} {float(m.p[i]):g}")
        for k, n in nets.items():
            print(f"  {k} descriptor {[round(float(x), 3) for x in n.hw]}  governor {[float(x) for x in n.gov]}  slew {[float(x) for x in n.slew]}")
    m.save(a.dst)
    print("wrote", a.dst)


if __name__ == "__main__":
    main()
