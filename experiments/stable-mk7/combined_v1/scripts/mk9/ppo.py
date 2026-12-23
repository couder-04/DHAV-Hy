"""MK8_Stable: rollout storage, PPO (adaptive-KL learning rate) and the supervised estimator update.

Simplified from the MK7 trainer: no phase head, no parent anchor, no distillation teachers. The symmetry loss is not needed
because the policy is mirror-averaged by construction (model.ActorCritic.mean_action). The estimator is trained on the true
body velocity and terrain/contact labels, with mirrored copies of every sample.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import constants as C
from model import ActorCritic, mirror_obs


class Rollout:
    def __init__(self, num_envs: int, device: torch.device):
        T, N = C.NUM_STEPS, num_envs
        z = lambda *s: torch.zeros((T, N) + s, device=device)
        self.obs = z(C.OBS_DIM)
        self.critic_obs = z(C.CRITIC_OBS_DIM)
        self.step_state = z(C.STEP_STATE_DIM)
        self.actions = z(16)
        self.log_probs = z()
        self.values = z()
        self.rewards = z()
        self.dones = z()
        self.mu = z(16)
        self.sigma = z(16)
        self.returns = z()
        self.advantages = z()
        self.aux = {"vel": z(3), "slip": z(4), "contact": z(4), "env": z(C.ENV_AUX_DIM), "terrain": z(4)}
        self.t = 0

    def add(self, obs, critic_obs, aux, actions, log_probs, values, rewards, dones, mu, sigma):
        t = self.t
        self.obs[t] = obs
        self.step_state[t] = aux["step_state"]
        self.critic_obs[t] = critic_obs
        for k in self.aux:
            self.aux[k][t] = aux[k]
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.values[t] = values
        self.rewards[t] = rewards
        self.dones[t] = dones
        self.mu[t] = mu
        self.sigma[t] = sigma
        self.t += 1

    def compute_returns(self, last_values: torch.Tensor) -> None:
        gae = torch.zeros_like(last_values)
        for t in reversed(range(C.NUM_STEPS)):
            next_v = last_values if t == C.NUM_STEPS - 1 else self.values[t + 1]
            not_done = 1.0 - self.dones[t]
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
        data = {"obs": flat(self.obs), "critic_obs": flat(self.critic_obs), "step_state": flat(self.step_state), "actions": flat(self.actions),
                "log_probs": flat(self.log_probs), "values": flat(self.values), "returns": flat(self.returns),
                "advantages": flat(self.advantages), "mu": flat(self.mu), "sigma": flat(self.sigma)}
        for k, v in self.aux.items():
            data["aux_" + k] = flat(v)
        for _ in range(C.NUM_EPOCHS):
            perm = torch.randperm(n, device=self.rewards.device)
            for i in range(C.NUM_MINIBATCHES):
                idx = perm[i * mb:(i + 1) * mb]
                yield {k: v[idx] for k, v in data.items()}


class PPO:
    def __init__(self, ac: ActorCritic):
        self.ac = ac
        self.lr = C.LR_INIT
        self.opt = torch.optim.Adam(ac.ac_parameters(), lr=self.lr)
        self.est_opt = torch.optim.Adam(ac.est_parameters(), lr=C.EST_LR)
        self.n_updates = 0
        self.teacher = None
        if C.ANCHOR_CKPT:                                   # sprint hardening: frozen anchor policy (the gallop being hardened)
            from model import load_weights
            dev = next(ac.parameters()).device
            self.teacher = ActorCritic().to(dev)
            load_weights(self.teacher, torch.load(C.ANCHOR_CKPT, map_location="cpu", weights_only=False)["model"])
            self.teacher.eval()
            for p_ in self.teacher.parameters():
                p_.requires_grad_(False)

    def update(self, ro: Rollout) -> dict[str, float]:
        self.n_updates += 1
        actor_on = 0.0 if self.n_updates <= C.CRITIC_WARMUP_ITERS else 1.0   # a fresh critic catches up before the policy moves
        keys = ("surrogate", "value", "entropy", "kl", "est_vel", "est_slip", "est_contact", "est_env", "est_terrain", "anchor")
        fr = min(1.0, (self.n_updates - 1) / max(1, C.ANCHOR_DECAY_ITERS))
        anc_w = C.ANCHOR_COEF[0] + (C.ANCHOR_COEF[1] - C.ANCHOR_COEF[0]) * fr
        stats = {k: 0.0 for k in keys}
        n = 0
        for b in ro.minibatches():
            dist = self.ac.distribution(b["obs"], b["step_state"])
            log_prob = dist.log_prob(b["actions"]).sum(-1)
            entropy = dist.entropy().sum(-1).mean()
            with torch.no_grad():
                mu, sigma = dist.mean, dist.stddev
                kl = (torch.log(sigma / b["sigma"]) + (b["sigma"].square() + (b["mu"] - mu).square()) / (2.0 * sigma.square()) - 0.5).sum(-1).mean()
                if actor_on > 0.0:
                    if kl > 2.0 * C.DESIRED_KL:
                        self.lr = max(C.LR_MIN, self.lr / 1.5)
                    elif 0.0 < kl < 0.5 * C.DESIRED_KL:
                        self.lr = min(C.LR_MAX, self.lr * 1.5)
                for g in self.opt.param_groups:
                    g["lr"] = self.lr
            ratio = torch.exp(log_prob - b["log_probs"])
            adv = b["advantages"]
            surrogate = -torch.min(ratio * adv, torch.clamp(ratio, 1 - C.CLIP_PARAM, 1 + C.CLIP_PARAM) * adv).mean()
            value_loss = (self.ac.value(b["critic_obs"]) - b["returns"]).square().mean()
            anchor = torch.zeros((), device=b["obs"].device)
            if self.teacher is not None and anc_w > 0.0:
                with torch.no_grad():
                    t_mu = self.teacher.mean_action(b["obs"], b["step_state"])
                anchor = 0.5 * ((dist.mean - t_mu) / dist.stddev.detach()).square().sum(-1).mean()
            loss = actor_on * (surrogate - C.ENTROPY_COEF * entropy + anc_w * anchor) + C.VALUE_COEF * value_loss
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.ac.ac_parameters(), C.MAX_GRAD_NORM)
            self.opt.step()

            # estimator: supervised, original + mirrored sample (left/right labels swap, lateral velocity flips)
            def est_terms(obs, vel, slip, cont, terr):
                p = self.ac.estimator.aux_predictions(obs)
                return {"vel": F.mse_loss(p["vel"], vel), "slip": F.mse_loss(p["slip"], slip),
                        "contact": F.binary_cross_entropy_with_logits(p["contact_logits"], cont),
                        "env": F.mse_loss(p["env"], b["aux_env"]), "terrain": F.mse_loss(p["terrain"], terr)}
            sw = [1, 0, 3, 2]
            t0 = est_terms(b["obs"], b["aux_vel"], b["aux_slip"], b["aux_contact"], b["aux_terrain"])
            t1 = est_terms(mirror_obs(b["obs"]), b["aux_vel"] * torch.tensor([1., -1., 1.], device=b["obs"].device),
                           b["aux_slip"][..., sw], b["aux_contact"][..., sw], b["aux_terrain"][..., sw])
            est_loss = 0.5 * sum(C.EST_COEF[k] * (t0[k] + t1[k]) for k in t0)
            self.est_opt.zero_grad()
            est_loss.backward()
            nn.utils.clip_grad_norm_(self.ac.est_parameters(), C.MAX_GRAD_NORM)
            self.est_opt.step()

            for k, v in (("anchor", anchor), ("surrogate", surrogate), ("value", value_loss), ("entropy", entropy), ("kl", kl), ("est_vel", t0["vel"]),
                         ("est_slip", t0["slip"]), ("est_contact", t0["contact"]), ("est_env", t0["env"]), ("est_terrain", t0["terrain"])):
                stats[k] += float(v.detach())
            n += 1
        stats = {k: v / n for k, v in stats.items()}
        stats["lr"] = self.lr
        return stats
