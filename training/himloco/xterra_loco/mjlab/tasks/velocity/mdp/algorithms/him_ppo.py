"""HIMPPO algorithm extending PPO with Hybrid Internal Model (HIM) auxiliary losses:
1. Estimation Loss: MSE loss between predicted 3D base linear velocity and ground truth.
2. Swap Loss: SwAV-style prototype assignment loss using Sinkhorn-Knopp normalization
   to prevent latent representation collapse.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import chain
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups, resolve_optimizer

from ..networks.him_actor_critic import HIMActor, HIMCritic, HIMActorCritic


def _tree_is_finite(value) -> bool:
    """Return whether every tensor in a rollout value is finite."""
    flags = []

    def collect(item) -> None:
        if torch.is_tensor(item):
            flags.append(torch.isfinite(item).all())
        elif isinstance(item, (Mapping, TensorDict)):
            for child in item.values():
                collect(child)
        elif isinstance(item, (tuple, list)):
            for child in item:
                collect(child)

    collect(value)
    if not flags:
        return True
    device = flags[0].device
    return bool(torch.stack([flag.to(device=device) for flag in flags]).all().item())


def _module_is_finite(module: nn.Module) -> bool:
    flags = [torch.isfinite(parameter).all() for parameter in module.parameters()]
    if not flags:
        return True
    device = flags[0].device
    return bool(torch.stack([flag.to(device=device) for flag in flags]).all().item())


def sinkhorn_knopp(scores: torch.Tensor, eps: float = 0.05, n_iters: int = 3) -> torch.Tensor:
    """Computes soft code assignments using the Sinkhorn-Knopp algorithm.

    Args:
        scores: [B, K] similarity logits between latent vectors and prototypes.
        eps: Entropic regularization parameter.
        n_iters: Number of normalization iterations.

    Returns:
        Q: [B, K] assignment matrix with column-marginal 1/B and row-marginal 1/K.
    """
    with torch.no_grad():
        # Subtract max per sample for numerical stability before exp
        M = scores.max(dim=-1, keepdim=True).values
        Q = torch.exp((scores - M) / eps).t()  # [K, B]
        K, B = Q.shape
        sum_Q = torch.sum(Q)
        if sum_Q < 1e-8 or not torch.isfinite(sum_Q):
            return torch.full((B, K), 1.0 / K, device=scores.device)
        Q /= sum_Q

        for _ in range(n_iters):
            # Normalize rows: sum to 1/K
            row_sum = torch.sum(Q, dim=1, keepdim=True)
            Q /= torch.clamp(row_sum, min=1e-8)
            Q /= K

            # Normalize columns: sum to 1/B
            col_sum = torch.sum(Q, dim=0, keepdim=True)
            Q /= torch.clamp(col_sum, min=1e-8)
            Q /= B

        Q *= B  # Columns sum to 1
        return Q.t()  # [B, K]


class HIMPPO(PPO):
    """PPO algorithm extended for the Hybrid Internal Model (HIM)."""

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        storage: RolloutStorage,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 0.001,
        max_grad_norm: float = 1.0,
        optimizer: str = "adam",
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        device: str = "cpu",
        # HIM-specific hyperparameters
        estimation_loss_coef: float = 1.0,
        swap_loss_coef: float = 0.1,
        num_prototypes: int = 32,
        sinkhorn_eps: float = 0.05,
        sinkhorn_iters: int = 3,
        temperature: float = 0.1,
        **kwargs,
    ) -> None:
        super().__init__(
            actor=actor,
            critic=critic,
            storage=storage,
            num_learning_epochs=num_learning_epochs,
            num_mini_batches=num_mini_batches,
            clip_param=clip_param,
            gamma=gamma,
            lam=lam,
            value_loss_coef=value_loss_coef,
            entropy_coef=entropy_coef,
            learning_rate=learning_rate,
            max_grad_norm=max_grad_norm,
            optimizer=optimizer,
            use_clipped_value_loss=use_clipped_value_loss,
            schedule=schedule,
            desired_kl=desired_kl,
            normalize_advantage_per_mini_batch=normalize_advantage_per_mini_batch,
            device=device,
            **{k: v for k, v in kwargs.items() if k in ("rnd_cfg", "symmetry_cfg", "multi_gpu_cfg")},
        )

        self.estimation_loss_coef = estimation_loss_coef
        self.swap_loss_coef = swap_loss_coef
        self.num_prototypes = num_prototypes
        self.sinkhorn_eps = sinkhorn_eps
        self.sinkhorn_iters = sinkhorn_iters
        self.temperature = temperature

        # Learnable prototypes for Sinkhorn-Knopp swap loss [K, 16]
        self.prototypes = nn.Linear(16, self.num_prototypes, bias=False).to(self.device)
        nn.init.orthogonal_(self.prototypes.weight)
        with torch.no_grad():
            self.prototypes.weight.copy_(F.normalize(self.prototypes.weight, p=2, dim=-1))

        # Re-initialize optimizer to include prototypes and all actor (estimator) parameters
        opt_cls = resolve_optimizer(optimizer)
        all_params = chain(self.actor.parameters(), self.critic.parameters(), self.prototypes.parameters())
        self.optimizer = opt_cls(all_params, lr=learning_rate)

    @staticmethod
    def construct_algorithm(obs: TensorDict, env, cfg: dict, device: str) -> HIMPPO:
        """Factory method to construct HIMPPO from configuration dictionaries."""
        alg_cfg = dict(cfg.get("algorithm", {}))
        actor_cfg = dict(cfg.get("actor", {}))
        critic_cfg = dict(cfg.get("critic", {}))

        # Pop class names
        alg_cfg.pop("class_name", None)
        actor_cfg.pop("class_name", None)
        critic_cfg.pop("class_name", None)

        # OnPolicyRunner.learn and the Logger index these keys unconditionally.
        # Base PPO.construct_algorithm fills them through resolve_rnd_config /
        # resolve_symmetry_config; this override bypasses both, so set them here.
        cfg["algorithm"].setdefault("rnd_cfg", None)
        cfg["algorithm"].setdefault("symmetry_cfg", None)

        num_one_step_obs = 60
        num_obs_history = 360
        num_actions = env.num_actions

        # Determine privileged obs dimension from critic observation
        critic_dim = 414
        if "critic" in obs:
            critic_dim = obs["critic"].shape[-1]
        privileged_dim = max(critic_dim - num_one_step_obs, 0)

        # Build Actor and Critic
        actor = HIMActor(
            num_one_step_obs=num_one_step_obs,
            num_obs_history=num_obs_history,
            num_actions=num_actions,
            actor_hidden_dims=actor_cfg.get("hidden_dims", (256, 128)),
            activation=actor_cfg.get("activation", "elu"),
            init_std=actor_cfg.get("distribution_cfg", {}).get("init_std", 1.0) if actor_cfg.get("distribution_cfg") else 1.0,
        ).to(device)

        critic = HIMCritic(
            current_obs_dim=num_one_step_obs,
            privileged_obs_dim=privileged_dim,
            hidden_dims=critic_cfg.get("hidden_dims", (512, 256, 128)),
            activation=critic_cfg.get("activation", "elu"),
        ).to(device)

        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], obs, [env.num_actions], device)

        alg = HIMPPO(
            actor=actor,
            critic=critic,
            storage=storage,
            device=device,
            **alg_cfg,
            multi_gpu_cfg=cfg.get("multi_gpu"),
        )
        return alg

    def compute_swap_loss(self, z: torch.Tensor) -> torch.Tensor:
        """Compute the SwAV-style swapped prototype assignment loss on latent vectors."""
        B = z.shape[0]
        if B < 2:
            return torch.tensor(0.0, device=self.device, requires_grad=True)

        # Normalize prototypes to unit sphere
        with torch.no_grad():
            w = F.normalize(self.prototypes.weight, p=2, dim=-1)
            self.prototypes.weight.copy_(w)

        # Projection onto prototypes
        scores = self.prototypes(z) / self.temperature

        half = B // 2
        scores_s = scores[:half]
        scores_t = scores[half : 2 * half]

        # Soft clustering assignments
        q_s = sinkhorn_knopp(scores_s, eps=self.sinkhorn_eps, n_iters=self.sinkhorn_iters)
        q_t = sinkhorn_knopp(scores_t, eps=self.sinkhorn_eps, n_iters=self.sinkhorn_iters)

        log_p_s = F.log_softmax(scores_s, dim=-1)
        log_p_t = F.log_softmax(scores_t, dim=-1)

        loss_s = -torch.sum(q_t * log_p_s, dim=-1).mean()
        loss_t = -torch.sum(q_s * log_p_t, dim=-1).mean()
        return 0.5 * (loss_s + loss_t)

    def update(self) -> dict[str, float]:
        """Runs PPO training updates extended with HIM Estimation Loss and Swap Loss."""
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy = 0.0
        mean_estimation_loss = 0.0
        mean_swap_loss = 0.0
        valid_updates = 0
        nonfinite_update_skips = 0

        # A resumed checkpoint with already-corrupted weights cannot be
        # repaired by skipping a minibatch. Fail here with a useful message
        # instead of allowing a distribution constructor to report a vague
        # "parameter contains NaN" error during action evaluation.
        if not all(
            _module_is_finite(module)
            for module in (self.actor, self.critic, self.prototypes)
        ):
            raise FloatingPointError(
                "HIMPPO parameters contain NaN or Inf before the PPO update; "
                "start from a finite checkpoint or investigate the prior update."
            )

        generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]

            # A single invalid simulation transition can otherwise poison the
            # actor distribution, return target, and every parameter in this
            # optimizer step. Drop that minibatch before the actor sees it.
            rollout_values = (
                batch.observations,
                batch.actions,
                batch.advantages,
                batch.returns,
                batch.values,
                batch.old_actions_log_prob,
                batch.old_distribution_params,
                batch.masks,
            )
            if not _tree_is_finite(rollout_values):
                self.optimizer.zero_grad(set_to_none=True)
                nonfinite_update_skips += 1
                continue

            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

            # Forward pass through actor
            self.actor(
                batch.observations,
                masks=batch.masks,
                hidden_state=batch.hidden_states[0],
                stochastic_output=True,
            )
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])

            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            if not _tree_is_finite((actions_log_prob, values, distribution_params, entropy)):
                self.optimizer.zero_grad(set_to_none=True)
                nonfinite_update_skips += 1
                continue

            # Adaptive KL Schedule
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = self.actor.get_kl_divergence(batch.old_distribution_params, distribution_params)
                    kl_mean = torch.mean(kl)

                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # PPO Surrogate Loss
            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
            surrogate = -torch.squeeze(batch.advantages) * ratio
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value Function Loss
            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            # HIM Estimator Predictions
            # Extract observation history [B, 360]
            if isinstance(batch.observations, (dict, TensorDict)):
                if "obs_history" in batch.observations:
                    obs_history = batch.observations["obs_history"]
                elif "actor" in batch.observations:
                    obs_history = batch.observations["actor"]
                else:
                    obs_history = batch.observations["current_obs"]
                critic_data = batch.observations.get("critic", None)
                gt_vel = batch.observations.get("gt_vel", None)
            else:
                obs_history = batch.observations
                critic_data = None
                gt_vel = None

            # Estimator forward pass
            estimator = getattr(self.actor, "estimator", None)
            if estimator is not None:
                est_out = estimator(obs_history)
                pred_vel = est_out[:, :3]
                z = est_out[:, 3:]
            else:
                pred_vel = torch.zeros((original_batch_size, 3), device=self.device)
                z = torch.zeros((original_batch_size, 16), device=self.device)

            # Ground truth velocity extraction (body-frame linear velocity [vx, vy, vz])
            if gt_vel is None and critic_data is not None and critic_data.shape[-1] >= 63:
                gt_vel = critic_data[:, 60:63]

            # 1. Estimation Loss (MSE between predicted 3D velocity and ground truth)
            if gt_vel is not None and estimator is not None:
                estimation_loss = F.mse_loss(pred_vel, gt_vel)
            else:
                estimation_loss = torch.tensor(0.0, device=self.device)

            # 2. Swap Loss (Sinkhorn-Knopp normalized representation loss)
            if estimator is not None:
                swap_loss = self.compute_swap_loss(z)
            else:
                swap_loss = torch.tensor(0.0, device=self.device)

            # Total Loss
            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy.mean()
                + self.estimation_loss_coef * estimation_loss
                + self.swap_loss_coef * swap_loss
            )

            if not _tree_is_finite(
                (surrogate_loss, value_loss, entropy, estimation_loss, swap_loss, loss)
            ):
                self.optimizer.zero_grad(set_to_none=True)
                nonfinite_update_skips += 1
                continue

            # Optimization Step
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradients = (
                parameter.grad
                for group in self.optimizer.param_groups
                for parameter in group["params"]
                if parameter.grad is not None
            )
            if not _tree_is_finite(tuple(gradients)):
                self.optimizer.zero_grad(set_to_none=True)
                nonfinite_update_skips += 1
                continue
            grad_norms = (
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm),
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm),
                nn.utils.clip_grad_norm_(self.prototypes.parameters(), self.max_grad_norm),
            )
            if not _tree_is_finite(grad_norms):
                self.optimizer.zero_grad(set_to_none=True)
                nonfinite_update_skips += 1
                continue
            self.optimizer.step()
            if not all(
                _module_is_finite(module)
                for module in (self.actor, self.critic, self.prototypes)
            ):
                raise FloatingPointError(
                    "HIMPPO optimizer produced NaN or Inf parameters; the last "
                    "finite checkpoint is still usable."
                )

            # Record loss metrics
            valid_updates += 1
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            mean_estimation_loss += estimation_loss.item()
            mean_swap_loss += swap_loss.item()

        if valid_updates:
            mean_value_loss /= valid_updates
            mean_surrogate_loss /= valid_updates
            mean_entropy /= valid_updates
            mean_estimation_loss /= valid_updates
            mean_swap_loss /= valid_updates

        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "estimation": mean_estimation_loss,
            "swap": mean_swap_loss,
            "nonfinite_update_skips": float(nonfinite_update_skips),
        }

        self.storage.clear()
        return loss_dict
