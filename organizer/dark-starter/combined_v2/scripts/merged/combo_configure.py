"""Edit an exported combined policy (merged/combo.py) without retraining.

    python merged/combo_configure.py IN.pt OUT.pt --show
    python merged/combo_configure.py IN.pt OUT.pt --fast off                      # base only (his network never drives)
    python merged/combo_configure.py IN.pt OUT.pt --set HG_VMAX=6.5 REQ_V=3.4      # switching parameters by name
    python merged/combo_configure.py IN.pt OUT.pt --base_set PL_MAX=6.0            # the base router's parameters (merged/configure.py names)
    python merged/combo_configure.py IN.pt OUT.pt --profile measured --latency_ms 22   # hardware descriptor of our base
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "mk9"))
from combo import P_NAMES  # noqa: E402
from configure import NAMES as BASE_NAMES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--fast", choices=["on", "off"], default=None)
    ap.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE")
    ap.add_argument("--base_set", nargs="+", default=[], metavar="NAME=VALUE")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--latency_ms", type=float, default=None)
    a = ap.parse_args()
    m = torch.jit.load(a.src, map_location="cpu")
    assert m.p.numel() in (19, 20, len(P_NAMES)), "not a combined policy (merged/combo.py)"   # 19 = combined_v1 (no BACK_MIN)
    if a.fast:
        m.p[P_NAMES.index("ENABLED")] = 1.0 if a.fast == "on" else 0.0
        print("fast trot network", a.fast)
    for kv in a.set:
        k, v = kv.split("=")
        m.p[P_NAMES.index(k)] = float(v)
        print(f"{k} = {float(v)}")
    for kv in a.base_set:
        k, v = kv.split("=")
        m.base.p[BASE_NAMES.index(k)] = float(v)
        print(f"base {k} = {float(v)}")
    if a.profile:
        if a.latency_ms is None:
            raise SystemExit("--latency_ms is required with --profile")
        from set_hardware import descriptor
        desc, hw = descriptor(a.profile, a.latency_ms)
        m.base.base.hw.copy_(torch.tensor(desc, dtype=torch.float32))
        print(f"base descriptor from {a.profile} ({hw})")
    if a.show or not (a.fast or a.set or a.base_set or a.profile):
        for i, n in enumerate(P_NAMES[:m.p.numel()]):
            print(f"  {n:12s} {float(m.p[i]):g}")
        print(f"  base router ENABLED (our old sprint) = {float(m.base.p[BASE_NAMES.index('ENABLED')]):g}, "
              f"PL_MAX = {float(m.base.p[BASE_NAMES.index('PL_MAX')]):g}; base leg shim {[round(float(x), 4) for x in m.corr_b[:3]]}")
    m.save(a.dst)
    print("wrote", a.dst)


if __name__ == "__main__":
    main()
