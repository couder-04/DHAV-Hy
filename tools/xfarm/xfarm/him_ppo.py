"""HIM-style PPO components for proprioceptive locomotion.

The deployed actor remains a conventional feed-forward MLP over the flattened
observation history. Auxiliary heads train its first hidden representation to
encode base velocity and privileged response/context features. The heads and
fixed target projection are training-only; ``MLPModel.as_jit`` exports only
the actor's observation normalizer and action MLP.

This is a compact HIM-inspired auxiliary objective, not a byte-for-byte
reimplementation of the ICLR paper's HIO algorithm. It uses the current
privileged critic response because rsl_rl's standard shuffled PPO minibatches
do not retain temporal successor pairs.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel


class HIMActor(MLPModel):
    """MLP policy with training-only velocity and response embedding heads."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        first = next((m for m in self.mlp if isinstance(m, nn.Linear)), None)
        if first is None:
            raise ValueError("HIMActor requires at least one hidden Linear layer")
        feature_dim = int(first.out_features)
        self.him_velocity_head = nn.Linear(feature_dim, 3)
        self.him_embedding_head = nn.Linear(feature_dim, 64)

    def him_outputs(self, obs: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        """Return auxiliary predictions from the actor's first hidden feature."""
        latent = self.get_latent(obs)
        feature = self.mlp[1](self.mlp[0](latent))
        velocity = self.him_velocity_head(feature)
        embedding = F.normalize(self.him_embedding_head(feature), dim=-1, eps=1e-6)
        return velocity, embedding


class HIMPPO(PPO):
    """PPO with a low-weight privileged velocity/context representation loss."""

    # Keep the auxiliary representation losses subordinate to PPO's policy
    # objective. They help infer velocity/context from proprioception but do
    # not prescribe a gait, so large coefficients can impede gait discovery.
    velocity_coef = 0.05
    contrastive_coef = 0.005
    temperature = 0.10

    def __init__(self, actor, critic, storage, *args, **kwargs):
        super().__init__(actor, critic, storage, *args, **kwargs)
        if not isinstance(actor, HIMActor):
            raise TypeError("HIMPPO requires HIMActor")
        self.him_enabled = critic.obs_dim >= 63
        self._target_projection: torch.Tensor | None = None
        if self.him_enabled and critic.obs_dim > 250:
            target_dim = 3 + critic.obs_dim - 250
            # Fixed random projection avoids a jointly trained target encoder
            # collapsing with the actor's contrastive representation.
            gen = torch.Generator(device="cpu").manual_seed(20261103)
            proj = torch.randn(target_dim, 64, generator=gen)
            nn.init.orthogonal_(proj)
            self._target_projection = proj.to(self.device)

    def _him_update(self) -> tuple[float, float]:
        if not self.him_enabled:
            return 0.0, 0.0
        if self._target_projection is None:
            return 0.0, 0.0

        velocity_total = 0.0
        contrastive_total = 0.0
        batches = 0
        # One auxiliary pass over each rollout, before PPO's multi-epoch pass.
        # PPO's optimizer is shared so actor features and auxiliary heads update
        # together, with a low loss weight limiting policy drift from old actions.
        generator = self.storage.mini_batch_generator(self.num_mini_batches, 1)
        for batch in generator:
            critic_obs = batch.observations.get("critic")
            if critic_obs is None or critic_obs.shape[-1] <= 250:
                continue
            velocity, embedding = self.actor.him_outputs(batch.observations)
            velocity_target = critic_obs[:, 60:63].detach()
            context_target = torch.cat((velocity_target, critic_obs[:, 250:].detach()), dim=-1)
            teacher = F.normalize(context_target @ self._target_projection, dim=-1, eps=1e-6)

            velocity_loss = F.smooth_l1_loss(velocity, velocity_target)
            # Full PPO minibatches can be >12k samples (4096 envs x 24 steps
            # / 8 batches). Bound the quadratic InfoNCE matrix so the auxiliary
            # objective fits a Kaggle T4 alongside MuJoCo and PPO activations.
            n_contrastive = min(embedding.shape[0], 1024)
            if embedding.shape[0] > n_contrastive:
                sample_idx = torch.randperm(embedding.shape[0], device=embedding.device)[:n_contrastive]
                embedding = embedding[sample_idx]
                teacher = teacher[sample_idx]
            logits = embedding @ teacher.T / self.temperature
            labels = torch.arange(logits.shape[0], device=logits.device)
            contrastive_loss = 0.5 * (
                F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
            )
            loss = self.velocity_coef * velocity_loss + self.contrastive_coef * contrastive_loss

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            self.optimizer.step()
            velocity_total += float(velocity_loss.detach())
            contrastive_total += float(contrastive_loss.detach())
            batches += 1

        if not batches:
            return 0.0, 0.0
        return velocity_total / batches, contrastive_total / batches

    def update(self) -> dict[str, float]:
        him_velocity, him_contrastive = self._him_update()
        losses = super().update()
        losses["him_velocity"] = him_velocity
        losses["him_contrastive"] = him_contrastive
        return losses
