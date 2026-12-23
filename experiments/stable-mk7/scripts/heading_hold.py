"""Heading-hold wrapper (runtime layer element) for any (B, 600) term-major policy (10 frames x 60, oldest first).

While the driver does not steer (|wz_cmd| < 0.02) and the forward command is > 0.5 m/s, the world heading rate is
estimated from the gyro and gravity vector,  psi_dot = -(w_y g_y + w_z g_z) / max(g_y^2 + g_z^2, 0.25),
integrated, and a PI law writes wz = clip(-k psi - ki int(psi), +-lim) into the yaw-command term the network sees
(all 10 frames, from a history of what was written). Otherwise the state is reset and the driver's command passes.
Formula and gains from hybrid_gait (measured there: hands-off drift 122.7 m -> 3.8 m).

usage: python heading_hold.py IN.pt OUT.pt [k ki lim]
"""
import sys

import torch


class HeadingHold(torch.nn.Module):
    def __init__(self, pol: torch.nn.Module, k: float = 1.0, ki: float = 0.25, lim: float = 0.6, dt: float = 0.02):
        super().__init__()
        self.pol = pol
        self.k, self.ki, self.lim, self.dt = float(k), float(ki), float(lim), float(dt)
        self.psi = torch.zeros(1)
        self.psi_i = torch.zeros(1)
        self.wz_hist = torch.zeros(1, 10)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        b = obs.shape[0]
        if self.psi.shape[0] != b:
            self.psi = torch.zeros(b)
            self.psi_i = torch.zeros(b)
            self.wz_hist = torch.zeros(b, 10)
        x = obs.clone()
        vx_cmd, wz_cmd = obs[:, 27], obs[:, 29]                 # newest command frame (cmd term = obs[:, 0:30])
        wy, wz = obs[:, 58] / 0.25, obs[:, 59] / 0.25          # newest gyro (term obs[:, 30:60], scaled 0.25)
        gy, gz = obs[:, 88], obs[:, 89]                        # newest projected gravity (term obs[:, 60:90])
        rate = -(wy * gy + wz * gz) / torch.clamp(gy * gy + gz * gz, min=0.25)
        on = (wz_cmd.abs() < 0.02) & (vx_cmd > 0.5)
        self.psi = torch.where(on, self.psi + rate * self.dt, torch.zeros_like(self.psi))
        bound = self.lim / max(self.ki, 1e-6)
        self.psi_i = torch.where(on, torch.clamp(self.psi_i + self.psi * self.dt, -bound, bound), torch.zeros_like(self.psi_i))
        out = torch.where(on, torch.clamp(-self.k * self.psi - self.ki * self.psi_i, -self.lim, self.lim), wz_cmd)
        self.wz_hist = torch.cat([self.wz_hist[:, 1:], out.unsqueeze(1)], dim=1)
        x[:, 2:30:3] = self.wz_hist
        return self.pol(x)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    k, ki, lim = (float(v) for v in (sys.argv[3:6] if len(sys.argv) >= 6 else (1.0, 0.25, 0.6)))
    pol = torch.jit.load(src, map_location="cpu").eval()
    m = torch.jit.script(HeadingHold(pol, k, ki, lim).eval())
    # sanity: with the hold inactive (zero forward command) the output equals the plain policy
    o = torch.randn(4, 600) * 0.1
    o[:, 0:30:3] = 0.0                                       # forward command 0 -> hold inactive
    o[:, 2:30:3] = 0.0                                       # no yaw command
    m0 = torch.jit.script(HeadingHold(pol, k, ki, lim).eval())
    assert torch.allclose(m0(o), pol(o), atol=1e-5), "inactive hold changed the output"
    m.save(dst)
    print("saved", dst, "k", k, "ki", ki, "lim", lim)


if __name__ == "__main__":
    main()
