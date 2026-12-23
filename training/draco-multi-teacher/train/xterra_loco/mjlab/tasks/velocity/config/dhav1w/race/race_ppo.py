"""RacePPO: stock rsl-rl PPO + three TRAINING-ONLY additions.

1. CaT (Constraints as Terminations, Chane-Sane et al. 2024, arXiv:2403.18765)
   Each step the env publishes a constraint vector c[B, K] >= 0
   (``env._race_cons``: leg-torque reserve, joint-speed reserve, self-contact,
   tilt > 34 deg, roll/pitch rate > 4 rad/s, soft joint limits). They become a
   termination probability
       delta = max_i p_i * clip(c_i / c_max_i, 0, 1)
   that discounts the future (dones := max(dones, delta)) and scales the
   positive part of the reward. Violations stop paying, with no reward
   weights to hand-tune per constraint.
2. Privileged auxiliary head on the actor's LAST HIDDEN layer. It regresses
   (true base velocity, wheel mu, rolling resistance, payload mass, COM, wear)
   from the "aux" observation group, so the blind trunk is pushed to encode
   what an RMA/HIM estimator would, without an extra network at deploy.
3. Mirror loss through rsl-rl's own Symmetry extension (``race_mirror``).

The deployed actor is still ``actor_state_dict`` = mlp.0/2/4/6 weights and the
16-d std. Extra keys saved here (race_*) are ignored by the evaluator and
stripped by scripts/export_final.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.algorithms import PPO

_DEFAULT_CAT = {
    "enabled": True,
    "names": ("torque", "jvel", "selfcol", "tilt", "angrate", "jlimit"),
    "p_start": (0.02, 0.02, 0.10, 0.10, 0.02, 0.02),
    "p_end": (0.25, 0.25, 0.90, 0.50, 0.25, 0.25),
    "ramp_iters": 1500,
    "tau": 0.97,
    "scale_negative_rewards": False,
    # "ramp": p grows on a fixed schedule (v1). "lagrange": each constraint's p is
    # a multiplier that rises while its violation frequency is above target and
    # falls when below (PPO-Lagrangian style dual ascent, applied to CaT's
    # termination probabilities), so no per-constraint weight is hand-tuned.
    "mode": "ramp",
    # target fraction of env-steps with c_i > 0: torque, jvel, selfcol, tilt, angrate, jlimit
    "targets": (0.10, 0.05, 0.005, 0.02, 0.05, 0.05),
    "lam_lr": 0.05,
    "p_min": 0.01,
    # Per-constraint ceilings (~1.5x v1's tested p_end). The soft joint-limit
    # term is > 0 on ~60 % of steps even at stance, so its multiplier must
    # not be allowed to run to 1.
    "p_max": (0.4, 0.4, 0.95, 0.75, 0.4, 0.4),
}
_DEFAULT_AUX = {"enabled": True, "coef": 0.5, "lr": 1.0e-3, "hidden": 64, "group": "aux"}


class RacePPO(PPO):
    def __init__(self, actor, critic, storage, cat_cfg: dict | None = None,
                 aux_cfg: dict | None = None, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        self.cat_cfg = {**_DEFAULT_CAT, **(cat_cfg or {})}
        self.aux_cfg = {**_DEFAULT_AUX, **(aux_cfg or {})}
        # Fractional "dones" need a float buffer (rsl-rl stores bytes).
        self.storage.dones = torch.zeros_like(self.storage.dones, dtype=torch.float32)
        k = len(self.cat_cfg["names"])
        self.cat_cmax = torch.ones(k, device=self.device)
        self.cat_p0 = torch.tensor(self.cat_cfg["p_start"], device=self.device)
        self.cat_p1 = torch.tensor(self.cat_cfg["p_end"], device=self.device)
        self.cat_lam = self.cat_p0.clone()
        self.cat_tgt = torch.tensor(self.cat_cfg["targets"], device=self.device)
        self.race_iters = 0
        self.uenv = None
        self.aux_head = None
        self.aux_opt = None
        self._cat_stats = torch.zeros(2 + k, device=self.device)
        self._cat_n = 0
        # Critic warm-up (RACE_CRITIC_WARMUP=N, default 0 = off): after a WARM START the
        # critic was trained on the donor's rewards, so its first advantages are wrong
        # and can push a good actor off course. For the first N updates only the critic
        # (and aux head) learn; the actor, its std and the adaptive LR stay frozen.
        # A resume (no XTERRA_WARM_START) never re-freezes.
        import os
        self._critic_warmup = (int(os.environ.get("RACE_CRITIC_WARMUP", "0"))
                               if os.environ.get("XTERRA_WARM_START") else 0)
        if os.environ.get("XTERRA_WARM_START"):
            # Fine-tuning a trained donor: start with fine-tuning LR to avoid policy collapse
            self.learning_rate = float(os.environ.get("RACE_WARM_LR", "3e-4"))
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate
        self._n_updates = 0
        # LR warm-up after a warm start (RACE_WARM_LR_ITERS=N, default 0 = off).
        # A fresh Adam's first steps move EVERY weight by ~lr whatever the gradient
        # size; on a converged donor that alone shifted the mean action by MSE 0.18
        # in one update (measured, lr 3e-4). Cap the LR at warm_lr*(k+1)/N for the
        # first N actor updates (k counts after the critic warm-up).
        self._lr_ramp = (int(os.environ.get("RACE_WARM_LR_ITERS", "0"))
                         if os.environ.get("XTERRA_WARM_START") else 0)
        self._lr_ramp_top = self.learning_rate

    # ------------------------------------------------------------ construction
    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        alg = PPO.construct_algorithm(obs, env, cfg, device)
        if isinstance(alg, RacePPO):
            alg._attach(env, obs)
        return alg

    def _attach(self, env, obs) -> None:
        self.uenv = getattr(env, "unwrapped", env)
        g = self.aux_cfg["group"]
        if self.aux_cfg["enabled"] and g in obs.keys():
            feat = list(self._raw_actor.mlp)[-1].in_features
            out = int(obs[g].shape[-1])
            h = int(self.aux_cfg["hidden"])
            self.aux_head = nn.Sequential(
                nn.Linear(feat, h), nn.ELU(), nn.Linear(h, out)
            ).to(self.device)
            self.aux_opt = torch.optim.Adam(self.aux_head.parameters(), lr=self.aux_cfg["lr"])
            print(f"[RacePPO] aux head {feat}->{h}->{out} on group '{g}'")
        else:
            print("[RacePPO] aux head disabled (no 'aux' obs group)")
        print(f"[RacePPO] CaT {'on' if self.cat_cfg['enabled'] else 'off'}: "
              f"{list(self.cat_cfg['names'])}")

    # ------------------------------------------------------------------- CaT
    def _cat_p(self) -> torch.Tensor:
        if self.cat_cfg["mode"] == "lagrange":
            return self.cat_lam
        u = min(1.0, self.race_iters / max(1, int(self.cat_cfg["ramp_iters"])))
        return self.cat_p0 + (self.cat_p1 - self.cat_p0) * u

    def process_env_step(self, obs, rewards, dones, extras) -> None:
        cons = getattr(self.uenv, "_race_cons", None) if self.uenv is not None else None
        if self.cat_cfg["enabled"] and cons is not None and cons.shape[-1] == self.cat_cmax.numel():
            c = cons.to(self.device).float()
            tau = float(self.cat_cfg["tau"])
            self.cat_cmax = torch.maximum(
                tau * self.cat_cmax + (1.0 - tau) * c.max(dim=0).values,
                torch.full_like(self.cat_cmax, 1e-3),
            )
            ratio = (c / self.cat_cmax).clamp(0.0, 1.0) * self._cat_p()
            delta = ratio.max(dim=1).values
            rewards = rewards.to(self.device)
            if self.cat_cfg["scale_negative_rewards"]:
                rewards = rewards * (1.0 - delta)
            else:
                rewards = torch.where(rewards > 0, rewards * (1.0 - delta), rewards)
            dones = torch.maximum(dones.to(self.device).float(), delta)
            self._cat_stats[0] += delta.mean()
            self._cat_stats[1] += (delta > 0).float().mean()
            self._cat_stats[2:] += (c > 0).float().mean(dim=0)
            self._cat_n += 1
        super().process_env_step(obs, rewards, dones, extras)

    # ------------------------------------------------------------------- aux
    def _features(self, obs) -> torch.Tensor:
        x = self._raw_actor.get_latent(obs)
        for layer in list(self._raw_actor.mlp)[:-1]:
            x = layer(x)
        return x

    # ---------------------------------------------------------------- update
    def update(self) -> dict[str, float]:  # noqa: C901 - mirrors rsl-rl PPO.update
        mean_value_loss = mean_surrogate_loss = mean_entropy = 0.0
        mean_symmetry_loss = 0.0 if self.symmetry else None
        mean_aux_loss = 0.0 if self.aux_head is not None else None
        mean_rnd_loss = 0.0 if self.rnd else None
        warm = self._n_updates < self._critic_warmup
        if self.actor.is_recurrent or self.critic.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        for batch in generator:
            original_batch_size = batch.observations.batch_size[0]
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1e-8)

            # aux targets/features on the ORIGINAL (un-mirrored) batch
            aux_loss = None
            if self.aux_head is not None:
                tgt = batch.observations[self.aux_cfg["group"]].detach()
                pred = self.aux_head(self._features(batch.observations))
                aux_loss = nn.functional.smooth_l1_loss(pred, tgt, beta=0.1)

            if self.symmetry:
                self.symmetry.augment_batch(batch, original_batch_size)

            self.actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0],
                       stochastic_output=True)
            actions_log_prob = self.actor.get_output_log_prob(batch.actions)
            values = self.critic(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1])
            distribution_params = tuple(p[:original_batch_size] for p in self.actor.output_distribution_params)
            entropy = self.actor.output_entropy[:original_batch_size]

            if self.desired_kl is not None and self.schedule == "adaptive" and not warm:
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
            k_act = self._n_updates - self._critic_warmup
            if self._lr_ramp and 0 <= k_act < self._lr_ramp:
                cap = max(1e-6, self._lr_ramp_top * (k_act + 1) / self._lr_ramp)
                self.learning_rate = min(self.learning_rate, cap)  # no jump when the ramp ends
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = self.learning_rate

            ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
            surrogate = -torch.squeeze(batch.advantages) * ratio
            surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param)
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = batch.values + (values - batch.values).clamp(-self.clip_param, self.clip_param)
                value_losses = (values - batch.returns).pow(2)
                value_losses_clipped = (value_clipped - batch.returns).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (batch.returns - values).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy.mean()
            if aux_loss is not None:
                loss = loss + float(self.aux_cfg["coef"]) * aux_loss

            rnd_loss = self.rnd.compute_loss(batch.observations[:original_batch_size]) if self.rnd else None
            if self.symmetry:
                symmetry_loss = self.symmetry.compute_loss(self.actor, batch, original_batch_size)
                if self.symmetry.use_mirror_loss:
                    loss = loss + self.symmetry.mirror_loss_coeff * symmetry_loss

            self.optimizer.zero_grad()
            if self.aux_opt is not None:
                self.aux_opt.zero_grad()
            loss.backward()
            if warm:
                for p in self.actor.parameters():
                    p.grad = None  # Adam skips params without grads
            if self.rnd:
                self.rnd.optimizer.zero_grad()
                rnd_loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.aux_opt is not None:
                nn.utils.clip_grad_norm_(self.aux_head.parameters(), self.max_grad_norm)
                self.aux_opt.step()
            if self.rnd:
                self.rnd.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy.mean().item()
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()
            if mean_aux_loss is not None:
                mean_aux_loss += aux_loss.item()

        n = self.num_learning_epochs * self.num_mini_batches
        loss_dict = {
            "value": mean_value_loss / n,
            "surrogate": mean_surrogate_loss / n,
            "entropy": mean_entropy / n,
        }
        if mean_rnd_loss is not None:
            loss_dict["rnd"] = mean_rnd_loss / n
        if mean_symmetry_loss is not None:
            loss_dict["symmetry"] = mean_symmetry_loss / n
        if mean_aux_loss is not None:
            loss_dict["race_aux"] = mean_aux_loss / n
        if self._cat_n > 0:
            s = (self._cat_stats / self._cat_n).tolist()
            loss_dict["cat_delta_mean"] = s[0]
            loss_dict["cat_active_frac"] = s[1]
            for name, v in zip(self.cat_cfg["names"], s[2:]):
                loss_dict[f"cat_viol_{name}"] = v
            if self.cat_cfg["mode"] == "lagrange" and not warm:
                viol = self._cat_stats[2:] / self._cat_n
                step = ((viol / self.cat_tgt.clamp(min=1e-4)) - 1.0).clamp(-1.0, 1.0)
                pmax = torch.as_tensor(self.cat_cfg["p_max"], device=self.device, dtype=self.cat_lam.dtype)
                self.cat_lam = torch.minimum(
                    (self.cat_lam + float(self.cat_cfg["lam_lr"]) * step).clamp(min=float(self.cat_cfg["p_min"])),
                    pmax)
                for name, v in zip(self.cat_cfg["names"], self.cat_lam.tolist()):
                    loss_dict[f"cat_lambda_{name}"] = v
            p = self._cat_p().tolist()
            loss_dict["cat_p_max"] = max(p)
            self._cat_stats.zero_()
            self._cat_n = 0
        if self._critic_warmup:
            loss_dict["critic_warmup"] = 1.0 if warm else 0.0
        self.race_iters += 1
        self._n_updates += 1
        self.storage.clear()
        return loss_dict

    # ------------------------------------------------------------ checkpoint
    def save(self) -> dict:
        d = super().save()
        if self.aux_head is not None:
            d["race_aux_state_dict"] = self.aux_head.state_dict()
        d["race_cat_cmax"] = self.cat_cmax.detach().cpu()
        d["race_cat_lambda"] = self.cat_lam.detach().cpu()
        d["race_iters"] = int(self.race_iters)
        return d

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        it = super().load(loaded_dict, load_cfg, strict)
        if self.aux_head is not None and "race_aux_state_dict" in loaded_dict:
            try:
                self.aux_head.load_state_dict(loaded_dict["race_aux_state_dict"])
            except RuntimeError as e:  # aux width changed between stages
                print(f"[RacePPO] aux head not restored: {e}")
        if it:
            if "race_cat_cmax" in loaded_dict and loaded_dict["race_cat_cmax"].numel() == self.cat_cmax.numel():
                self.cat_cmax = loaded_dict["race_cat_cmax"].to(self.device)
            lam = loaded_dict.get("race_cat_lambda")
            if lam is not None and lam.numel() == self.cat_lam.numel():
                self.cat_lam = lam.to(self.device)
            self.race_iters = int(loaded_dict.get("race_iters", 0))
        return it
