"""Left-right mirror averaging for deployed TorchScript nets: a_sym = 0.5 * (pi(o) + M_a(pi(M_o(o)))).
Observation layout: terms [cmd3, gyro3, grav3, qrel16, dq16, last_action16, pose3], each stored term-major with H frames,
oldest first (flat size H*60). Same maps as the training symmetry loss (joint permutation and sign flips)."""
import torch
from torch import nn

LEG_SWAP = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]
JOINT_SIGN = [-1.0 if i % 4 == 0 else 1.0 for i in range(16)]
TERMS = [  # (dim, permutation, sign) per frame
    (3, [0, 1, 2], [1.0, -1.0, -1.0]),
    (3, [0, 1, 2], [-1.0, 1.0, -1.0]),
    (3, [0, 1, 2], [1.0, -1.0, 1.0]),
    (16, LEG_SWAP, [JOINT_SIGN[j] for j in LEG_SWAP]),
    (16, LEG_SWAP, [JOINT_SIGN[j] for j in LEG_SWAP]),
    (16, LEG_SWAP, [JOINT_SIGN[j] for j in LEG_SWAP]),
    (3, [0, 1, 2], [1.0, 1.0, -1.0]),
]


def obs_map(hist):
    perm, sign, off = [], [], 0
    for d, p, s in TERMS:
        for h in range(hist):
            perm += [off + h * d + i for i in p]
            sign += list(s)
        off += hist * d
    return torch.tensor(perm, dtype=torch.long), torch.tensor(sign, dtype=torch.float32)


def act_map():
    return torch.tensor(LEG_SWAP, dtype=torch.long), torch.tensor([JOINT_SIGN[j] for j in LEG_SWAP], dtype=torch.float32)


class MirrorAvg(nn.Module):
    """inner_a always sees o, inner_b (an independent copy) always sees M(o), so stateful nets keep consistent buffers."""
    def __init__(self, inner_a, inner_b, hist: int = 6, enable: bool = True):
        super().__init__()
        self.a = inner_a
        self.b = inner_b
        P, S = obs_map(hist)
        A, AS = act_map()
        self.register_buffer("P", P)
        self.register_buffer("S", S)
        self.register_buffer("A", A)
        self.register_buffer("AS", AS)

    @torch.jit.export
    def reset(self):
        self.a.reset()
        self.b.reset()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        a1 = self.a(obs)
        om = torch.index_select(obs, -1, self.P) * self.S
        a2 = self.b(om)
        a2 = torch.index_select(a2, -1, self.A) * self.AS
        return 0.5 * (a1 + a2)


class WithReset(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    @torch.jit.export
    def reset(self):
        pass

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.inner(obs)


def load_r(path):
    m = torch.jit.load(path, map_location="cpu")
    return m if hasattr(m, "reset") else torch.jit.script(WithReset(m))


def wrap_dir(src_dir, out_dir, hist=6):
    import os, shutil
    m = MirrorAvg(load_r(os.path.join(src_dir, "final.pt")), load_r(os.path.join(src_dir, "final.pt")), hist)
    s = torch.jit.script(m)
    os.makedirs(out_dir, exist_ok=True)
    s.save(os.path.join(out_dir, "final.pt"))
    for f in ("deploy.yaml", "agent.yaml"):
        if os.path.exists(os.path.join(src_dir, f)):
            shutil.copy(os.path.join(src_dir, f), out_dir)
    return s
