#!/usr/bin/env python3
"""One stateless policy file with two gears. The high gear stays engaged while the command is above the shift point OR the robot is still
rolling faster than rim_shift (wheel rim speed read from the newest joint-velocity frame). A stop command at 6 m/s therefore stays with the
high-speed network until the robot has slowed, instead of handing a fast robot to the low-speed network. 600 in, 16 out, no memory.
    python gearbox2.py low.pt high.pt out.pt --shift 4.02 --rim_shift 4.5
"""
import argparse

import torch


class Gearbox2(torch.nn.Module):
    def __init__(self, low, high, shift: float, rim_shift: float):
        super().__init__()
        self.low, self.high = low, high
        self.shift = float(shift)
        self.rim_shift = float(rim_shift)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        rim = torch.clamp(obs[:, 397:410:4] / 0.05, min=0.0).mean(dim=1) * 0.086
        fast = (obs[:, 27] > self.shift) | (rim > self.rim_shift)
        if bool(fast.all()):
            return self.high(obs)
        if not bool(fast.any()):
            return self.low(obs)
        return torch.where(fast.unsqueeze(1), self.high(obs), self.low(obs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("low"); ap.add_argument("high"); ap.add_argument("out")
    ap.add_argument("--shift", type=float, default=4.02)
    ap.add_argument("--rim_shift", type=float, default=4.5)
    a = ap.parse_args()
    lo = torch.jit.load(a.low, map_location="cpu").eval()
    hi = torch.jit.load(a.high, map_location="cpu").eval()
    m = torch.jit.script(Gearbox2(lo, hi, a.shift, a.rim_shift).eval())
    x = torch.zeros(3, 600)
    x[0, 0:30:3], x[1, 0:30:3], x[2, 0:30:3] = 1.0, a.shift - 0.01, a.shift + 0.5
    y = m(x)
    assert y.shape == (3, 16) and torch.allclose(y[1], lo(x[1:2])[0], atol=1e-4, rtol=1e-4) and torch.allclose(y[2], hi(x[2:3])[0], atol=1e-4, rtol=1e-4)
    x2 = torch.zeros(1, 600)
    x2[0, 397:410:4] = 5.5 / 0.086 * 0.05      # rolling at 5.5 m/s with a zero command: the high gear must answer
    assert torch.allclose(m(x2), hi(x2), atol=1e-4, rtol=1e-4)
    m.save(a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
