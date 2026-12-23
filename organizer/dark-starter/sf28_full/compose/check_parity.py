#!/usr/bin/env python3
"""check_parity.py A.pt B.pt : run two stateful policies side by side and report the largest action difference.

4 episodes x 1500 steps (30 s each): random observations around an upright pose, the last-action slots fed back
from A's own output, forward commands either stepped through 0/1/3/6/9.5/11/-1/0 m/s or swept 0.4..10.4 m/s, so
every gear (roll, mid, sprint, lateral, stair) and switch is exercised. Prints 0 for identical behaviour."""
import sys
import torch


def main():
    a = torch.jit.load(sys.argv[1], map_location="cpu").eval()
    b = torch.jit.load(sys.argv[2], map_location="cpu").eval()
    torch.manual_seed(0); md = 0.0
    steps = [0.0, 1.0, 3.0, 6.0, 9.5, 11.0, -1.0, 0.0]
    for ep in range(4):
        a.reset(); b.reset(); last = torch.zeros(1, 16)
        with torch.no_grad():
            for s in range(1500):
                o = torch.randn(1, 360) * 0.15
                v = steps[(s // 200) % 8] if ep % 2 == 0 else 0.4 + (s % 300) / 30.0
                for k in range(6):
                    o[0, 3 * k] = v
                o[0, 36:54] += torch.tensor([0, 0, -1.0]).repeat(6)
                o[0, 246:342] = torch.cat([o[0, 262:342], last[0]])
                ya = a(o); yb = b(o)
                md = max(md, float((ya - yb).abs().max())); last = ya
    print(f"max abs action difference over 6000 steps: {md:.3e}")
    sys.exit(0 if md == 0.0 else 1)


if __name__ == "__main__":
    main()
