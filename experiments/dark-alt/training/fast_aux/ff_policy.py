"""A plain feed-forward policy: 10-frame history (600) -> 16 actions, no state, no wrapper.

Estimator: Conv1d over the 10 chronological frames -> velocity estimate (3) and a unit-norm latent (16).
Actor: MLP on [current frame (60), velocity estimate, latent] -> 16 actions.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from fast_aux.model import unpack_obs_frames


class FFEstimator(nn.Module):
    def __init__(self, pad: int = 1):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(60, 64, 3, padding=pad), nn.ELU(),
            nn.Conv1d(64, 32, 3, padding=pad), nn.ELU(),
            nn.Flatten(), nn.Linear(320, 128), nn.ELU(),
        )
        self.vel_head = nn.Sequential(nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 3))
        self.z_head = nn.Linear(128, 16)

    def forward(self, frames: torch.Tensor):
        h = self.encoder(frames.transpose(1, 2))
        return self.vel_head(h), F.normalize(self.z_head(h), p=2.0, dim=-1)


class FFPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.estimator = FFEstimator()
        self.actor = nn.Sequential(
            nn.Linear(79, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 16),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        frames = unpack_obs_frames(obs)
        v_hat, z = self.estimator(frames)
        return self.actor(torch.cat([frames[:, -1, :], v_hat, z], dim=-1))


def from_scripted(path: str) -> FFPolicy:
    """Copy the estimator + actor weights out of a TorchScript policy with the same layers."""
    ts = torch.jit.load(path, map_location="cpu")
    sd = {k: v for k, v in ts.state_dict().items() if k.startswith(("estimator.encoder", "estimator.vel_head",
                                                                    "estimator.z_head", "actor"))}
    m = FFPolicy()
    m.load_state_dict(sd, strict=True)
    return m.eval()


def export(model: FFPolicy, path: str) -> None:
    model = model.cpu().eval()
    torch.jit.script(model).save(path)


class FFAdapter(nn.Module):
    """The recurrent-policy interface the PPO trainer uses (forward_step / forward_sequence), for FFPolicy."""

    hidden_dim = 1

    def __init__(self, net: FFPolicy | None = None):
        super().__init__()
        self.net = net or FFPolicy()

    def forward_step(self, obs, h):
        return self.net(obs), None, h

    def forward_sequence(self, obs_seq):
        b, t, d = obs_seq.shape
        mu = self.net(obs_seq.reshape(b * t, d)).reshape(b, t, -1)
        return mu, None, None, None
