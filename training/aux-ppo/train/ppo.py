"""Rollout storage + PPO update (adaptive-KL learning rate) + estimator update."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import constants as C
from model import ActorCritic


class Rollout:
    def __init__(self, num_envs: int, device: torch.device):
        T, N = C.NUM_STEPS, num_envs
        z = lambda *s: torch.zeros((T, N) + s, device=device)
        self.obs = z(C.OBS_DIM)
        self.critic_obs = z(C.CRITIC_OBS_DIM)
        self.actions = z(16)
        self.log_probs = z()
        self.values = z()
        self.rewards = z()
        self.dones = z()
        self.cat_discount = z()
        self.mu = z(16)
        self.sigma = z(16)
        self.returns = z()
        self.advantages = z()
        self.aux = {"vel": z(3), "slip": z(4), "contact": z(4), "env": z(5), "terrain": z(4)}
        self.t = 0

    def add(self, obs, critic_obs, aux, actions, log_probs, values, rewards, dones, mu, sigma,
            cat_discount: torch.Tensor | None = None):
        t = self.t
        self.obs[t] = obs
        self.critic_obs[t] = critic_obs
        for k in self.aux:
            self.aux[k][t] = aux[k]
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.values[t] = values
        self.rewards[t] = rewards
        self.dones[t] = dones
        self.cat_discount[t] = torch.ones_like(dones) if cat_discount is None else cat_discount
        self.mu[t] = mu
        self.sigma[t] = sigma
        self.t += 1

    def compute_returns(self, last_values: torch.Tensor) -> None:
        gae = torch.zeros_like(last_values)
        for t in reversed(range(C.NUM_STEPS)):
            next_v = last_values if t == C.NUM_STEPS - 1 else self.values[t + 1]
            not_done = (1.0 - self.dones[t]) * self.cat_discount[t]
            delta = self.rewards[t] + C.GAMMA * next_v * not_done - self.values[t]
            gae = delta + C.GAMMA * C.LAM * not_done * gae
            self.advantages[t] = gae
        self.returns = self.advantages + self.values
        a = self.advantages
        self.advantages = (a - a.mean()) / (a.std() + 1e-8)
        self.t = 0

    def minibatches(self):
        n = self.rewards.numel()
        mb = n // C.NUM_MINIBATCHES
        flat = lambda x: x.reshape(n, *x.shape[2:])
        data = {
            "obs": flat(self.obs), "critic_obs": flat(self.critic_obs), "actions": flat(self.actions),
            "log_probs": flat(self.log_probs), "values": flat(self.values), "returns": flat(self.returns),
            "advantages": flat(self.advantages), "mu": flat(self.mu), "sigma": flat(self.sigma),
        }
        for k, v in self.aux.items():
            data["aux_" + k] = flat(v)
        for _ in range(C.NUM_EPOCHS):
            perm = torch.randperm(n, device=self.rewards.device)
            for i in range(C.NUM_MINIBATCHES):
                idx = perm[i * mb:(i + 1) * mb]
                yield {k: v[idx] for k, v in data.items()}


PERM_16 = [4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11]
SIGN_16 = [-1., 1., 1., 1., -1., 1., 1., 1., -1., 1., 1., 1., -1., 1., 1., 1.]


def mirror_actions(a: torch.Tensor) -> torch.Tensor:
    s = torch.tensor(SIGN_16, device=a.device, dtype=a.dtype)
    return a[..., PERM_16] * s


def mirror_obs(obs: torch.Tensor) -> torch.Tensor:
    b = obs.shape[0]
    f = obs.reshape(b, C.HISTORY_LEN, C.ONE_STEP_OBS)
    cmd = f[..., 0:3] * torch.tensor([1., -1., -1.], device=f.device)
    gyro = f[..., 3:6] * torch.tensor([-1., 1., -1.], device=f.device)
    grav = f[..., 6:9] * torch.tensor([1., -1., 1.], device=f.device)
    s = torch.tensor(SIGN_16, device=f.device, dtype=f.dtype)
    qrel = f[..., 9:25][..., PERM_16] * s
    dq = f[..., 25:41][..., PERM_16] * s
    act = f[..., 41:57][..., PERM_16] * s
    pose = f[..., 57:60] * torch.tensor([1., 1., -1.], device=f.device)
    return torch.cat([cmd, gyro, grav, qrel, dq, act, pose], dim=-1).reshape(b, -1)


class PPO:
    def __init__(self, ac: ActorCritic, ac_anchor: ActorCritic | None = None, anchor_coef: float = 0.0):
        self.ac = ac
        self.ac_anchor = ac_anchor
        if self.ac_anchor is not None:
            self.ac_anchor.eval()
            for p in self.ac_anchor.parameters():
                p.requires_grad = False
        self.anchor_coef = anchor_coef
        self.lr = C.LR_INIT
        self.opt = torch.optim.Adam(ac.ac_parameters(), lr=self.lr)
        self.est_opt = torch.optim.Adam(ac.est_parameters(), lr=C.EST_LR)

    def update(self, ro: Rollout) -> dict[str, float]:
        stats = {k: 0.0 for k in ("surrogate", "value", "entropy", "kl", "sym", "anchor", "est_vel", "est_slip",
                                  "est_contact", "est_env", "est_terrain")}
        n = 0
        for b in ro.minibatches():
            # ---------------- PPO (actor + critic) ----------------
            dist = self.ac.distribution(b["obs"])
            log_prob = dist.log_prob(b["actions"]).sum(-1)
            entropy = dist.entropy().sum(-1).mean()

            with torch.no_grad():
                mu, sigma = dist.mean, dist.stddev
                kl = (torch.log(sigma / b["sigma"])
                      + (b["sigma"].square() + (b["mu"] - mu).square()) / (2.0 * sigma.square())
                      - 0.5).sum(-1).mean()
                if kl > 2.0 * C.DESIRED_KL:
                    self.lr = max(C.LR_MIN, self.lr / 1.5)
                elif 0.0 < kl < 0.5 * C.DESIRED_KL:
                    self.lr = min(C.LR_MAX, self.lr * 1.5)
                for g in self.opt.param_groups:
                    g["lr"] = self.lr

            ratio = torch.exp(log_prob - b["log_probs"])
            adv = b["advantages"]
            surrogate = -torch.min(ratio * adv,
                                   torch.clamp(ratio, 1 - C.CLIP_PARAM, 1 + C.CLIP_PARAM) * adv).mean()
            # Unclipped value loss (bug fix: no +-0.2 value clipping)
            value_loss = (self.ac.value(b["critic_obs"]) - b["returns"]).square().mean()

            # Actor bilateral mirror loss
            mirr_obs_b = mirror_obs(b["obs"])
            with torch.no_grad():
                mirr_mean_target = mirror_actions(dist.mean)
            mirr_mean_pred = self.ac.actor(self.ac.actor_input(mirr_obs_b))
            sym_loss = F.mse_loss(mirr_mean_pred, mirr_mean_target)

            # Advantage-Gated Self-Anchor to frozen stageA/model_3000.pt
            anchor_loss = torch.tensor(0.0, device=b["obs"].device)
            if self.ac_anchor is not None and self.anchor_coef > 0.0:
                with torch.no_grad():
                    anchor_mean = self.ac_anchor.actor(self.ac_anchor.actor_input(b["obs"]))
                    gate = (b["advantages"] < C.ANCHOR_ADV_THRESHOLD).float().unsqueeze(-1)
                anchor_loss = (gate * (dist.mean - anchor_mean).square()).mean()

            loss = (surrogate + C.VALUE_COEF * value_loss - C.ENTROPY_COEF * entropy
                    + 2.0 * sym_loss + self.anchor_coef * anchor_loss)

            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.ac.ac_parameters(), C.MAX_GRAD_NORM)
            self.opt.step()

            # ---------------- Estimator (supervised + mirror aux) ----------------
            pred = self.ac.estimator.aux_predictions(b["obs"])
            l_vel = F.mse_loss(pred["vel"], b["aux_vel"])
            l_slip = F.mse_loss(pred["slip"], b["aux_slip"])
            l_contact = F.binary_cross_entropy_with_logits(pred["contact_logits"], b["aux_contact"])
            l_env = F.mse_loss(pred["env"], b["aux_env"])
            l_terrain = F.mse_loss(pred["terrain"], b["aux_terrain"])
            est_loss = (C.EST_COEF["vel"] * l_vel + C.EST_COEF["slip"] * l_slip
                        + C.EST_COEF["contact"] * l_contact + C.EST_COEF["env"] * l_env
                        + C.EST_COEF["terrain"] * l_terrain)

            pred_m = self.ac.estimator.aux_predictions(mirr_obs_b)
            target_vel_m = b["aux_vel"] * torch.tensor([1., -1., 1.], device=b["aux_vel"].device)
            target_slip_m = b["aux_slip"][..., [1, 0, 3, 2]]
            target_cont_m = b["aux_contact"][..., [1, 0, 3, 2]]
            target_terr_m = b["aux_terrain"][..., [1, 0, 3, 2]]

            l_vel_m = F.mse_loss(pred_m["vel"], target_vel_m)
            l_slip_m = F.mse_loss(pred_m["slip"], target_slip_m)
            l_cont_m = F.binary_cross_entropy_with_logits(pred_m["contact_logits"], target_cont_m)
            l_env_m = F.mse_loss(pred_m["env"], b["aux_env"])
            l_terr_m = F.mse_loss(pred_m["terrain"], target_terr_m)
            est_loss_m = (C.EST_COEF["vel"] * l_vel_m + C.EST_COEF["slip"] * l_slip_m
                          + C.EST_COEF["contact"] * l_cont_m + C.EST_COEF["env"] * l_env_m
                          + C.EST_COEF["terrain"] * l_terr_m)
            est_loss_total = 0.5 * (est_loss + est_loss_m)

            self.est_opt.zero_grad()
            est_loss_total.backward()
            nn.utils.clip_grad_norm_(self.ac.est_parameters(), C.MAX_GRAD_NORM)
            self.est_opt.step()

            for k, v in (("surrogate", surrogate), ("value", value_loss), ("entropy", entropy),
                         ("kl", kl), ("sym", sym_loss), ("est_vel", l_vel), ("est_slip", l_slip),
                         ("est_contact", l_contact), ("est_env", l_env), ("est_terrain", l_terrain)):
                stats[k] += float(v.detach()) if torch.is_tensor(v) else float(v)
            n += 1
        stats = {k: v / n for k, v in stats.items()}
        stats["lr"] = self.lr
        return stats
