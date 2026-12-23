"""Zero-init residual graft of a 25-frame history encoder onto the 6-frame MLP actor.

Pieces (all importable without a simulator):
  * TERM_DIMS / newest_index(): where the newest frame sits inside the 360-d term-major obs.
  * TCNEncoder: Conv1d(60,64,5,s2) - ELU - Conv1d(64,64,3,s2) - ELU - Conv1d(64,32,3) - ELU - Linear(96,32).
  * TCNMLPModel: rsl_rl MLPModel subclass. Actor obs groups are (actor, tcn_hist); the trunk MLP keeps its
    360-input layout (same state-dict keys), the graft is h1 = ELU(W1 obs + b1 + Wz z) with Wz = 0 at start.
  * install_env_history(): patches the mjlab ObservationManager so an extra obs group "tcn_hist" carries a
    25-frame ring of the newest actor frame (same backfill-on-reset rule as the 6-frame history).
  * TCNDeploy: scriptable inference module with its own ring buffer (input 360, output 16).
  * build_obs360(): helper that makes 360-d term-major observations from a sequence of 60-d frames.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

N_HIST = 25
FRAME = 60
HIST6 = 6
OBS = FRAME * HIST6  # 360
# actor group terms, in order: command, ang_vel, gravity, joint_pos(16 incl. wheels), joint_vel, last_action, pose_command
TERM_DIMS = [3, 3, 3, 16, 16, 16, 3]
LAST_ACTION_TERM = 5
Z_DIM = 32
HIST_GROUP = "tcn_hist"
# bounded action-residual mode (set by train_tcn before the model is built): out = mlp(obs6) + R*tanh(head([z, newest]))
RESIDUAL = 0.0
RES_STD_MAX = 0.15
HEAD_DIMS = (Z_DIM + FRAME, 128, 64, 16)


def make_head() -> nn.Sequential:
    h = nn.Sequential(
        nn.Linear(HEAD_DIMS[0], HEAD_DIMS[1]),
        nn.ELU(),
        nn.Linear(HEAD_DIMS[1], HEAD_DIMS[2]),
        nn.ELU(),
        nn.Linear(HEAD_DIMS[2], HEAD_DIMS[3]),
    )
    nn.init.zeros_(h[4].weight)
    nn.init.zeros_(h[4].bias)
    return h


def newest_index() -> Tensor:
    """Indices into the 360-d obs that pick the newest frame (last 'd' values of each term's 6-frame block)."""
    idx, off = [], 0
    for d in TERM_DIMS:
        idx.extend(range(off + (HIST6 - 1) * d, off + HIST6 * d))
        off += HIST6 * d
    assert off == OBS and len(idx) == FRAME
    return torch.tensor(idx, dtype=torch.long)


def last_action_slice() -> tuple[int, int]:
    o = sum(TERM_DIMS[:LAST_ACTION_TERM])
    return o, o + TERM_DIMS[LAST_ACTION_TERM]


def build_obs360(frames: Tensor) -> Tensor:
    """frames (T, 60) of one episode -> (T, 360) term-major obs with first-frame backfill (as the env does)."""
    T = frames.shape[0]
    pad = torch.cat([frames[:1].expand(HIST6 - 1, FRAME), frames], 0)  # (T+5, 60)
    out = torch.zeros(T, OBS)
    off_f = 0
    off_o = 0
    for d in TERM_DIMS:
        blk = torch.stack([pad[k : k + T, off_f : off_f + d] for k in range(HIST6)], 1)  # (T, 6, d) oldest first
        out[:, off_o : off_o + HIST6 * d] = blk.reshape(T, -1)
        off_f += d
        off_o += HIST6 * d
    return out


class TCNEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.c1 = nn.Conv1d(FRAME, 64, 5, stride=2)
        self.c2 = nn.Conv1d(64, 64, 3, stride=2)
        self.c3 = nn.Conv1d(64, 32, 3)
        self.act = nn.ELU()
        self.fc = nn.Linear(32 * 3, Z_DIM)

    def forward(self, ring: Tensor) -> Tensor:
        """ring (B, 25, 60), oldest first -> z (B, 32)."""
        x = ring.transpose(1, 2).contiguous()
        x = self.act(self.c1(x))
        x = self.act(self.c2(x))
        x = self.act(self.c3(x))
        return self.fc(x.flatten(1))


# --------------------------------------------------------------------------- training model
from rsl_rl.models.mlp_model import MLPModel  # noqa: E402


class TCNMLPModel(MLPModel):
    def __init__(
        self,
        obs,
        obs_groups,
        obs_set,
        output_dim,
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=False,
        distribution_cfg=None,
    ) -> None:
        assert not obs_normalization, "graft assumes no obs normalisation (as the warm start)"
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims, activation, False, distribution_cfg)
        assert self.obs_dim == OBS + N_HIST * FRAME, self.obs_dim
        self.enc = TCNEncoder()
        self.residual = float(RESIDUAL) > 0.0
        if self.residual:
            self.head = make_head()
            self.register_buffer("res_r", torch.tensor(float(RESIDUAL)))
            # base frozen by train_tcn (zero-grad hooks + exact restore); requires_grad stays True so the
            # symmetry / kl_anchor / caps aux steps (which backprop through mlp) do not raise
            self.register_buffer("idx", newest_index(), persistent=False)
        else:
            self.wz = nn.Linear(Z_DIM, hidden_dims[0], bias=False)
            nn.init.zeros_(self.wz.weight)

    def _get_latent_dim(self) -> int:
        return OBS

    def net(self, latent: Tensor) -> Tensor:
        x = latent[:, :OBS].contiguous()
        ring = latent[:, OBS:].reshape(-1, N_HIST, FRAME)
        z = self.enc(ring)
        if self.residual:
            base = self.mlp(x)
            return base + self.res_r * torch.tanh(self.head(torch.cat([z, x.index_select(1, self.idx)], dim=1)))
        layers = list(self.mlp)
        h = layers[1](layers[0](x) + self.wz(z))
        for layer in layers[2:]:
            h = layer(h)
        return h

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        latent = self.get_latent(obs, masks, hidden_state)
        out = self.net(latent)
        if self.distribution is not None:
            if stochastic_output:
                self.distribution.update(out)
                return self.distribution.sample()
            return self.distribution.deterministic_output(out)
        return out

    def load_state_dict(self, state_dict, strict=True, **kw):
        """A plain checkpoint (no enc./wz. keys) loads with the graft left at its zero-init."""
        sd = dict(state_dict)
        own = super().state_dict()
        for k, v in own.items():
            if k.startswith(("enc.", "wz.", "head.", "res_r")) and k not in sd:
                sd[k] = v
        out = super().load_state_dict(sd, strict=strict, **kw)
        if self.residual and self.distribution is not None and hasattr(self.distribution, "std_param"):
            with torch.no_grad():  # exploration only through the bounded head: keep the std small
                self.distribution.std_param.data.clamp_(max=float(RES_STD_MAX))
        return out

    def as_jit(self):
        return export_module_from_state(self.state_dict())

    def as_onnx(self, verbose):
        raise NotImplementedError("stateful history buffer: use export_tcn.py (TorchScript)")


# --------------------------------------------------------------------------- env-side history ring
def tcn_hist_obs(env) -> Tensor:
    om = getattr(env, "observation_manager", None)
    ring = getattr(om, "_tcn_ring", None) if om is not None else None
    if ring is None:
        return torch.zeros(env.num_envs, N_HIST * FRAME, device=env.device)
    return ring.reshape(env.num_envs, -1)


_PATCHED = False


def install_env_history() -> None:
    """Patch ObservationManager.compute_group once: after the 'actor' group is computed (and its 6-frame term
    buffers pushed), push the newest 60-d frame into a (N, 25, 60) ring, with first-frame backfill on reset rows."""
    global _PATCHED
    if _PATCHED:
        return
    from mjlab.managers.observation_manager import ObservationManager

    orig = ObservationManager.compute_group

    def compute_group(self, group_name, update_history=False):
        out = orig(self, group_name, update_history)
        if group_name == "actor" and HIST_GROUP in self._group_obs_term_names:
            _push(self)
        return out

    def _push(self) -> None:
        names = self._group_obs_term_names["actor"]
        bufs = [self._group_obs_term_history_buffer["actor"][n] for n in names]
        last = bufs[-1]
        if getattr(self, "_tcn_dims_ok", None) is None:
            dims = [tuple(d)[0] // HIST6 for d in self._group_obs_term_dim["actor"]]
            assert dims == TERM_DIMS, f"actor term dims {dims} != {TERM_DIMS}"
            self._tcn_dims_ok = True
            self._tcn_ptr = None
        if last._pointer == self._tcn_ptr:
            return  # no new push in this call
        self._tcn_ptr = last._pointer
        frame = torch.cat([b._buffer[b._pointer] for b in bufs], dim=1)  # (N, 60) newest frame
        ring = getattr(self, "_tcn_ring", None)
        if ring is None:
            ring = frame.unsqueeze(1).repeat(1, N_HIST, 1)
        else:
            ring = torch.cat([ring[:, 1:], frame.unsqueeze(1)], dim=1)
            fresh = last._num_pushes == 1
            if bool(fresh.any()):
                ring = torch.where(fresh.view(-1, 1, 1), frame.unsqueeze(1).expand_as(ring), ring)
        self._tcn_ring = ring

    ObservationManager.compute_group = compute_group
    _PATCHED = True


def add_hist_group(env_cfg) -> None:
    from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg

    env_cfg.observations[HIST_GROUP] = ObservationGroupCfg(
        terms={"hist": ObservationTermCfg(func=tcn_hist_obs)}, concatenate_terms=True, enable_corruption=False
    )


# --------------------------------------------------------------------------- deployable module
class TCNDeploy(nn.Module):
    """Input (B, 360) deploy obs -> (B, 16) action mean. Keeps its own 25-frame ring (reset on first call, on a
    batch-size change, or when the newest last-action frame is all zero)."""

    def __init__(self, hidden=(512, 256, 128)) -> None:
        super().__init__()
        self.l0 = nn.Linear(OBS, hidden[0])
        self.l1 = nn.Linear(hidden[0], hidden[1])
        self.l2 = nn.Linear(hidden[1], hidden[2])
        self.l3 = nn.Linear(hidden[2], 16)
        self.enc = TCNEncoder()
        self.wz = nn.Linear(Z_DIM, hidden[0], bias=False)
        self.act = nn.ELU()
        self.register_buffer("idx", newest_index(), persistent=False)
        self.nh = N_HIST
        self.nf = FRAME
        self.la0 = FRAME_LA0
        self.la1 = FRAME_LA1
        self.register_buffer("ring", torch.zeros(1, N_HIST, FRAME), persistent=False)
        self.register_buffer("valid", torch.zeros(1, dtype=torch.bool), persistent=False)

    @torch.jit.export
    def reset(self) -> None:
        self.valid = torch.zeros_like(self.valid)

    def _ring(self, x: Tensor) -> Tensor:
        """Update the ring from the newest frame of x; returns the ring (B, 25, 60)."""
        B = x.shape[0]
        frame = x.index_select(1, self.idx)  # (B, 60)
        if self.ring.shape[0] != B:
            self.ring = torch.zeros(B, self.nh, self.nf, dtype=x.dtype, device=x.device)
            self.valid = torch.zeros(B, dtype=torch.bool, device=x.device)
        fresh = (~self.valid) | (frame[:, self.la0 : self.la1].abs().sum(dim=1) == 0)
        shifted = torch.cat([self.ring[:, 1:], frame.unsqueeze(1)], dim=1)
        full = frame.unsqueeze(1).expand(B, self.nh, self.nf)
        ring = torch.where(fresh.view(B, 1, 1), full, shifted)
        self.ring = ring
        self.valid = torch.ones_like(self.valid)
        return ring

    def forward(self, x: Tensor) -> Tensor:
        ring = self._ring(x)
        z = self.enc(ring)
        h = self.act(self.l0(x) + self.wz(z))
        h = self.act(self.l1(h))
        h = self.act(self.l2(h))
        return self.l3(h)


class TCNDeployRes(TCNDeploy):
    """Action-residual variant: out = base_mlp(obs6) + R * tanh(head([z, newest frame]))."""

    def __init__(self, r: float, hidden=(512, 256, 128)) -> None:
        super().__init__(hidden)
        del self.wz
        self.head = make_head()
        self.r = float(r)

    def forward(self, x: Tensor) -> Tensor:
        ring = self._ring(x)
        z = self.enc(ring)
        h = self.act(self.l0(x))
        h = self.act(self.l1(h))
        h = self.act(self.l2(h))
        base = self.l3(h)
        return base + self.r * torch.tanh(self.head(torch.cat([z, x.index_select(1, self.idx)], dim=1)))


# last-action slice within the 60-d newest frame
FRAME_LA0 = sum(TERM_DIMS[:LAST_ACTION_TERM])
FRAME_LA1 = FRAME_LA0 + TERM_DIMS[LAST_ACTION_TERM]


def export_module_from_state(sd: dict) -> TCNDeploy:
    res = "head.0.weight" in sd
    m = TCNDeployRes(float(sd["res_r"])) if res else TCNDeploy()
    new = {}
    for i, name in zip((0, 2, 4, 6), ("l0", "l1", "l2", "l3")):
        for p in ("weight", "bias"):
            new[f"{name}.{p}"] = sd[f"mlp.{i}.{p}"].detach().cpu().float()
    for k, v in sd.items():
        if k.startswith(("enc.", "wz.", "head.")):
            new[k] = v.detach().cpu().float()
    missing, unexpected = m.load_state_dict(new, strict=False)
    allowed = {k for k in missing if k.startswith(("enc.", "wz."))}
    assert set(missing) == allowed and not unexpected, (missing, unexpected)
    if allowed and not res:  # plain checkpoint: graft is inert
        nn.init.zeros_(m.wz.weight)
    return m.eval()
