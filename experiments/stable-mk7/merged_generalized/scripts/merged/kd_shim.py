"""Damping shim: run a policy trained with leg damping KD_TRAINED under a deploy file with KD_FILE (same stiffness).

The PD is tau = kp (q_t - q) - kd dq. Moving the target by (kd_file - kd_trained) dq / kp gives the trained law exactly when
dq is constant over a policy step (it is sampled at 50 Hz from the newest observation frame). Wheels are velocity joints
(tau = kd (w_t - w)) and get no correction.

    python merged/kd_shim.py IN.pt OUT.pt --kd_trained 1.0 0.5 0.3 --kd_file 1.0 1.0 1.0
"""
from __future__ import annotations
import argparse
import torch
import torch.nn as nn

KP = 40.0
SCALE = (0.125, 0.25, 0.25)          # action scale of hip / thigh / calf (deploy.yaml)


class KdShim(nn.Module):
    def __init__(self, inner: torch.jit.ScriptModule, corr: torch.Tensor):
        super().__init__()
        self.inner = inner
        self.register_buffer("corr", corr)          # (16,) action units per rad/s

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        a = self.inner(obs)
        dq = obs[:, 250 + 9 * 16:250 + 10 * 16] / 0.05            # newest joint_vel_rel frame (term-major)
        return a + self.corr * dq


def corr_vector(kd_trained, kd_file) -> torch.Tensor:
    c = torch.zeros(16)
    for leg in range(4):
        for j in range(3):
            c[4 * leg + j] = (kd_file[j] - kd_trained[j]) / KP / SCALE[j]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--kd_trained", type=float, nargs=3, required=True)
    ap.add_argument("--kd_file", type=float, nargs=3, required=True)
    a = ap.parse_args()
    m = KdShim(torch.jit.load(a.src, map_location="cpu"), corr_vector(a.kd_trained, a.kd_file)).eval()
    torch.jit.script(m).save(a.dst)
    print("wrote", a.dst, m.corr.tolist()[:4])


if __name__ == "__main__":
    main()
