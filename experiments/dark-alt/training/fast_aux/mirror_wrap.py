"""Left-right mirror averaging for the recurrent student (same mapping as the original submission's module).

Two copies of the deploy network, each with its own recurrent state: one sees the observation, the other always
sees its left-right mirror. The output is the average of the first action and the mirrored second action, so a
constant steering bias cancels exactly.

    python -m fast_aux.mirror_wrap <policy dir in> <policy dir out>
"""
import copy
import shutil
import sys
from pathlib import Path

import torch
import torch.nn as nn


class MirrorAveraged(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net_a = net
        self.net_b = copy.deepcopy(net)
        perm = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]
        sign = [-1., 1., 1., 1., -1., 1., 1., 1., -1., 1., 1., 1., -1., 1., 1., 1.]
        self.register_buffer("perm_16", torch.tensor(perm, dtype=torch.long))
        self.register_buffer("sign_16", torch.tensor(sign, dtype=torch.float32))
        self.register_buffer("cmd_sign", torch.tensor([1., -1., -1.], dtype=torch.float32))
        self.register_buffer("gyro_sign", torch.tensor([-1., 1., -1.], dtype=torch.float32))
        self.register_buffer("grav_sign", torch.tensor([1., -1., 1.], dtype=torch.float32))
        self.register_buffer("pose_sign", torch.tensor([1., 1., -1.], dtype=torch.float32))

    def mirror_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """Term-major (B, 600): [cmd 30 | gyro 30 | grav 30 | qrel 160 | dq 160 | act 160 | pose 30]."""
        b = obs.shape[0]
        cmd = (obs[:, 0:30].reshape(b, 10, 3) * self.cmd_sign).reshape(b, 30)
        gyro = (obs[:, 30:60].reshape(b, 10, 3) * self.gyro_sign).reshape(b, 30)
        grav = (obs[:, 60:90].reshape(b, 10, 3) * self.grav_sign).reshape(b, 30)
        qrel = (obs[:, 90:250].reshape(b, 10, 16)[:, :, self.perm_16] * self.sign_16).reshape(b, 160)
        dq = (obs[:, 250:410].reshape(b, 10, 16)[:, :, self.perm_16] * self.sign_16).reshape(b, 160)
        act = (obs[:, 410:570].reshape(b, 10, 16)[:, :, self.perm_16] * self.sign_16).reshape(b, 160)
        pose = (obs[:, 570:600].reshape(b, 10, 3) * self.pose_sign).reshape(b, 30)
        return torch.cat([cmd, gyro, grav, qrel, dq, act, pose], dim=-1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        a1 = self.net_a(obs)
        a2 = self.net_b(self.mirror_obs(obs))
        return 0.5 * (a1 + a2[:, self.perm_16] * self.sign_16)


def wrap(src_dir: str, dst_dir: str):
    src, dst = Path(src_dir), Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    net = torch.jit.load(str(src / "final.pt"), map_location="cpu").eval()
    w = torch.jit.script(MirrorAveraged(net).eval())
    w.save(str(dst / "final.pt"))
    if src.resolve() != dst.resolve():
        shutil.copy(src / "deploy.yaml", dst / "deploy.yaml")
    return dst / "final.pt"


if __name__ == "__main__":
    print(wrap(sys.argv[1], sys.argv[2]))
