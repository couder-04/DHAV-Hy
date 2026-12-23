"""1e x 2d grid for xfarm (Note 8): history plain or layered, x guesser off or on, in one network (D19).

configure_env(env_cfg, exp)     -> actor history length; adds a "guess" observation group with the
                                   simulator's true values the guesser learns from (training only)
configure_agent(agent_cfg, exp) -> installs GuessActor and GuessPPO by import path

The four cells share this file and differ only in config.yaml (`stage2: {history, guesser}`), so the
cell without a guesser and with plain history runs the same code as the others: a fair comparison.

GuessActor
  history  plain:   the frames as given (6 frames x 60 numbers)
           layered: from a 50-frame window (D12): raw last 10 frames, every 5th older frame, two
                    exponential averages (about 1 s and 3 s), and the largest wheel-effort value
                    in the window (the grip running maximum, Note 7 section 4). Stateless, so it exports.
  guesser  off: the action network reads the history features only
           on:  a small network guesses each true value with a mean and a spread ("how sure", D17);
                the action network reads [features, means, spreads]. The guesser learns only from the
                true values (Gaussian negative log-likelihood); PPO never changes it (detached).
GuessPPO  = PPO plus one guesser pass over each rollout before the PPO epochs (as HIM-PPO does).
"""
from __future__ import annotations

import copy
import sys
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel

WIDTHS = (3, 3, 3, 16, 16, 16, 3)    # one frame: command, gyro, gravity, joint pos, joint vel, last action, pose
FRAME = sum(WIDTHS)                  # 60
WHEEL = (3, 7, 11, 15)               # wheel joints in policy joint order (hip, thigh, calf, wheel per leg)
GUESS_TERMS = ("base_lin_vel", "foot_contact")   # 3 + 4 true values; to be widened after 2a
CFG = {"history": "plain", "guesser": False}     # set from exp["stage2"] in configure_agent


class Layers(nn.Module):
    """History features. Input: actor observation, term-major, oldest first, H frames of 60."""

    def __init__(self, H: int, layered: bool):
        super().__init__()
        self.H, self.layered = H, layered
        self.widths: List[int] = list(WIDTHS)   # a list attribute: TorchScript cannot loop over a global tuple
        age = torch.arange(H - 1, -1, -1, dtype=torch.float32)          # frames, oldest first
        for name, a in (("w1", 0.04), ("w3", 0.013)):                   # about 1 s and 3 s at 50 Hz
            w = a * (1 - a) ** age
            self.register_buffer(name, w / w.sum())
        self.register_buffer("wheel", torch.tensor(WHEEL))

    def out_dim(self) -> int:
        if not self.layered:
            return self.H * FRAME
        return (10 + len(range(0, self.H - 10, 5)) + 2) * FRAME + 1

    def frames(self, x: torch.Tensor) -> torch.Tensor:
        out, o = [], 0
        for k in self.widths:
            out.append(x[:, o:o + self.H * k].reshape(-1, self.H, k))
            o += self.H * k
        return torch.cat(out, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.layered:
            return x
        f = self.frames(x)
        raw, thin = f[:, -10:].flatten(1), f[:, 0:self.H - 10:5].flatten(1)
        e1, e3 = (f * self.w1[None, :, None]).sum(1), (f * self.w3[None, :, None]).sum(1)
        wq = f[:, :, 25:41].index_select(2, self.wheel) / 0.05               # wheel speed, rad/s
        wa = f[:, :, 41:57].index_select(2, self.wheel)                      # wheel action
        effort = (0.5 * (5.0 * wa - wq)).abs().amax(dim=[1, 2]).unsqueeze(-1)  # kd_w (5 a - w), N m
        return torch.cat([raw, thin, e1, e3, effort], -1)


def _history(obs_dim: int) -> int:
    assert obs_dim % FRAME == 0, f"actor obs {obs_dim} is not a whole number of {FRAME}-number frames"
    return obs_dim // FRAME


class GuessActor(MLPModel):
    def __init__(self, obs, obs_groups, obs_set, output_dim, *args, **kwargs):
        self._n_guess = int(obs["guess"].shape[-1]) if (CFG["guesser"] and "guess" in obs.keys()) else 0
        super().__init__(obs, obs_groups, obs_set, output_dim, *args, **kwargs)
        self.layers = Layers(_history(self.obs_dim), CFG["history"] == "layered")
        d = self.layers.out_dim()
        self.guesser = (nn.Sequential(nn.Linear(d, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                                      nn.Linear(128, 2 * self._n_guess)) if self._n_guess else None)

    def _get_latent_dim(self) -> int:
        d = Layers(_history(self.obs_dim), CFG["history"] == "layered").out_dim()
        return d + 2 * self._n_guess

    def features(self, obs) -> torch.Tensor:
        return self.layers(super().get_latent(obs))

    def guess(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.guesser(feats); n = out.shape[-1] // 2
        return out[..., :n], out[..., n:].clamp(-10.0, 10.0)

    def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
        feats = self.features(obs)
        if self.guesser is None:
            return feats
        mu, logvar = self.guess(feats)
        return torch.cat([feats, mu.detach(), (0.5 * logvar).exp().detach()], -1)

    def as_jit(self) -> nn.Module:
        return _ExportGuess(self) if self.guesser is not None else _ExportPlain(self)


class _ExportPlain(nn.Module):
    def __init__(self, m: GuessActor):
        super().__init__()
        self.obs_normalizer, self.layers, self.mlp = (copy.deepcopy(m.obs_normalizer), copy.deepcopy(m.layers),
                                                      copy.deepcopy(m.mlp))
        self.out = m.distribution.as_deterministic_output_module() if m.distribution is not None else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.mlp(self.layers(self.obs_normalizer(x))))

    @torch.jit.export
    def reset(self) -> None:
        pass


class _ExportGuess(_ExportPlain):
    def __init__(self, m: GuessActor):
        super().__init__(m)
        self.guesser = copy.deepcopy(m.guesser)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.layers(self.obs_normalizer(x))
        g = self.guesser(f); n = g.shape[-1] // 2              # slices, not chunk-unpacking: script-safe
        return self.out(self.mlp(torch.cat([f, g[..., :n], (0.5 * g[..., n:].clamp(-10.0, 10.0)).exp()], -1)))


class GuessPPO(PPO):
    guess_coef = 1.0

    def _guess_update(self) -> float:
        if getattr(self.actor, "guesser", None) is None:
            return 0.0
        total, n = 0.0, 0
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, 1):
            target = batch.observations.get("guess")
            if target is None:
                return 0.0
            mu, logvar = self.actor.guess(self.actor.features(batch.observations).detach())
            loss = F.gaussian_nll_loss(mu, target.detach(), logvar.exp())
            self.optimizer.zero_grad()
            (self.guess_coef * loss).backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            self.optimizer.step()
            total, n = total + float(loss.detach()), n + 1
        return total / max(n, 1)

    def update(self) -> dict[str, float]:
        g = self._guess_update()
        losses = super().update()
        losses["guess_nll"] = g
        return losses


def configure_env(env_cfg, exp):
    s = exp.get("stage2", {})
    env_cfg.observations["actor"].history_length = 50 if s.get("history") == "layered" else 6
    crit = env_cfg.observations["critic"]
    have = [k for k in GUESS_TERMS if k in crit.terms]
    if not have:
        raise SystemExit(f"none of the guess terms {GUESS_TERMS} is a critic term; critic has {sorted(crit.terms)}")
    if len(have) < len(GUESS_TERMS):
        print(f"[g2x2] guess terms missing from the critic, left out: {sorted(set(GUESS_TERMS) - set(have))}")
    env_cfg.observations["guess"] = type(crit)(
        terms={k: copy.deepcopy(crit.terms[k]) for k in have}, concatenate_terms=True, enable_corruption=False)
    return env_cfg


def configure_agent(agent_cfg, exp):
    s = exp.get("stage2", {})
    CFG.update(history=s.get("history", "plain"), guesser=bool(s.get("guesser", False)))
    agent_cfg.actor.class_name = "pulsar_g2x2:GuessActor"
    agent_cfg.algorithm.class_name = "pulsar_g2x2:GuessPPO"
    return agent_cfg


# xfarm loads this file from its path without registering it, so register it under a fixed name:
# rsl_rl then resolves "pulsar_g2x2:GuessActor" and "pulsar_g2x2:GuessPPO" to the classes above.
_this = sys.modules.get(__name__)
if _this is None:
    import types
    _this = types.ModuleType("pulsar_g2x2")
    _this.__dict__.update(globals())
sys.modules["pulsar_g2x2"] = _this
