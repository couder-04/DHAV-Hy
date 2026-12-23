"""Write the real hardware into an exported MK9 TorchScript, without retraining.

    python set_hardware.py final.pt final_hw.pt --profile measured --latency_ms 18 [--vx_cap 3.0]
    python set_hardware.py final.pt final_unknown.pt --unknown            # back to "hardware unknown" (zeros)

The descriptor is what the policy was trained to read (constants "Hardware descriptor"); it is derived from the dyno
profile in ../dyno/curves.yaml relative to the official motors:
    leg_k        = thigh stall / 40        (legs share the actuator; the knee is the same motor through 2:1)
    leg_speed    = thigh no-load / 19.0315
    wheel_k      = wheel stall / 14
    wheel_noload = wheel no-load speed (rad/s, where its drive capacity reaches 0)
    latency_ms   = measured command-to-torque delay of the real control stack
Values outside the trained ranges are refused (the policy cannot adapt to them): retrain or fine-tune instead.
The governor cap (--vx_cap) should be the top speed the release gate validated for this hardware.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "dyno"))
import constants as C  # noqa: E402
from dyno import load_profile  # noqa: E402


def descriptor(profile: str, latency_ms: float) -> tuple[list[float], dict]:
    p = load_profile(profile)
    th, wh = p.group("thigh"), p.group("wheel")
    hw = dict(leg_k=th.stall / 40.0, leg_speed=th.no_load_speed() / 19.0315, wheel_k=wh.stall / 14.0,
              wheel_noload=wh.no_load_speed(), latency_ms=latency_ms)
    ranges = dict(leg_k=C.LEG_STRENGTH_RANGE, leg_speed=C.LEG_SPEED_RANGE, wheel_k=C.WHEEL_STRENGTH_RANGE,
                  wheel_noload=C.WHEEL_NOLOAD_RANGE, latency_ms=(0.0, 1000.0 * (3 * C.POLICY_DT + (len(C.SUBLAG_PROBS) - 1) * C.SIM_DT)))
    bad = {k: (round(v, 3), ranges[k]) for k, v in hw.items() if not (ranges[k][0] - 1e-6 <= v <= ranges[k][1] + 1e-6)}
    if bad:
        raise SystemExit(f"outside the trained ranges, the policy cannot adapt to: {bad}. Fine-tune with these ranges instead.")
    desc = [1.0, (hw["leg_k"] - 0.8) / 0.2, (hw["leg_speed"] - 0.925) / 0.125, (hw["wheel_k"] - 0.925) / 0.125,
            (hw["wheel_noload"] - 50.0) / 10.0, (latency_ms - 30.0) / 30.0]
    return desc, hw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--latency_ms", type=float, default=None)
    ap.add_argument("--vx_cap", type=float, default=None)
    ap.add_argument("--unknown", action="store_true")
    ap.add_argument("--slew", type=float, nargs=2, default=None, help="command slew up / down m/s^2 (0 0 = off)")
    a = ap.parse_args()
    m = torch.jit.load(a.src, map_location="cpu")
    if a.unknown:
        m.hw.zero_()
        print("descriptor: unknown (zeros)")
    elif a.profile:
        if a.latency_ms is None:
            raise SystemExit("--latency_ms is required with --profile (measure it on the robot)")
        desc, hw = descriptor(a.profile, a.latency_ms)
        m.hw.copy_(torch.tensor(desc, dtype=torch.float32))
        print(f"descriptor from profile {a.profile}: {hw} -> {[round(x, 3) for x in desc]}")
    if a.vx_cap is not None:
        if not (0.0 < a.vx_cap <= C.VX_MAX):
            raise SystemExit(f"vx cap must be in (0, {C.VX_MAX}] (trained range)")
        m.gov[0] = float(a.vx_cap)
        print(f"governor vx cap {a.vx_cap} m/s")
    if a.slew is not None:
        m.slew.copy_(torch.tensor(a.slew, dtype=torch.float32))
        print(f"command slew up {a.slew[0]} / down {a.slew[1]} m/s^2")
    m.save(a.dst)
    print(f"wrote {a.dst}")


if __name__ == "__main__":
    main()
