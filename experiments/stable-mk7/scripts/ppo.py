"""Rollout storage + PPO update (adaptive-KL learning rate) + estimator update."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import constants as C
from model import PERM, SIGN, ActorCritic, ParentPolicy


class Rollout:
    def __init__(self, num_envs: int, device: torch.device):
        T, N = C.NUM_STEPS, num_envs
        z = lambda *s: torch.zeros((T, N) + s, device=device)
        self.obs = z(C.OBS_DIM)
        self.critic_obs = z(C.CRITIC_OBS_DIM)
        self.phase_in = z(C.PHASE_DIM)
        self.actions = z(16)
        self.log_probs = z()
        self.values = z()
        self.rewards = z()
        self.dones = z()
        self.mu = z(16)
        self.sigma = z(16)
        self.returns = z()
        self.advantages = z()
        self.t1 = z(16)               # teacher labels (filled by PPO.label_teacher)
        self.t1_ok = z()              # 1 where a label exists
        self.aux = {"vel": z(3), "slip": z(4), "contact": z(4), "env": z(5), "terrain": z(4), "phase": z(2), "alpha": z(), "phase_labeled": z()}
        self.t = 0

    def add(self, obs, critic_obs, aux, phase_in, actions, log_probs, values, rewards, dones, mu, sigma):
        t = self.t
        self.obs[t] = obs
        self.critic_obs[t] = critic_obs
        self.phase_in[t] = phase_in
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
        data = {"obs": flat(self.obs), "critic_obs": flat(self.critic_obs), "phase_in": flat(self.phase_in),
                "actions": flat(self.actions), "log_probs": flat(self.log_probs), "values": flat(self.values),
                "returns": flat(self.returns), "advantages": flat(self.advantages), "mu": flat(self.mu), "sigma": flat(self.sigma),
                "t1": flat(self.t1), "t1_ok": flat(self.t1_ok)}
        for k, v in self.aux.items():
            data["aux_" + k] = flat(v)
        for _ in range(C.NUM_EPOCHS):
            perm = torch.randperm(n, device=self.rewards.device)
            for i in range(C.NUM_MINIBATCHES):
                idx = perm[i * mb:(i + 1) * mb]
                yield {k: v[idx] for k, v in data.items()}


def mirror_actions(a: torch.Tensor) -> torch.Tensor:
    return a[..., PERM] * torch.tensor(SIGN, device=a.device, dtype=a.dtype)


def mirror_obs(obs: torch.Tensor) -> torch.Tensor:
    b = obs.shape[0]
    f = obs.reshape(b, C.HISTORY_LEN, C.ONE_STEP_OBS)
    s = torch.tensor(SIGN, device=f.device, dtype=f.dtype)
    cmd = f[..., 0:3] * torch.tensor([1., -1., -1.], device=f.device)
    gyro = f[..., 3:6] * torch.tensor([-1., 1., -1.], device=f.device)
    grav = f[..., 6:9] * torch.tensor([1., -1., 1.], device=f.device)
    qrel = f[..., 9:25][..., PERM] * s
    dq = f[..., 25:41][..., PERM] * s
    act = f[..., 41:57][..., PERM] * s
    pose = f[..., 57:60] * torch.tensor([1., 1., -1.], device=f.device)
    return torch.cat([cmd, gyro, grav, qrel, dq, act, pose], dim=-1).reshape(b, -1)


class PPO:
    def __init__(self, ac: ActorCritic, parent: ParentPolicy | None = None, teacher=None, teacher2=None):
        self.ac = ac
        self.parent = parent
        self.teacher = teacher        # stateless TorchScript policy (deploy layout in, 16 actions out) copied below DISTILL_V_MAX
        self.teacher2 = teacher2      # second teacher: copied on settled straight sprints, so the base speed is not lost
        if parent is not None:
            parent.eval()
            for p in parent.parameters():
                p.requires_grad = False
        self.lr = C.LR_INIT
        self.opt = torch.optim.Adam(ac.ac_parameters(), lr=self.lr)
        self.est_opt = torch.optim.Adam([{"params": ac.est_parameters(), "lr": C.EST_LR},
                                         {"params": ac.phase_parameters(), "lr": C.PHASE_LR}])

    @torch.no_grad()
    def label_teacher(self, ro: Rollout) -> None:
        """Teacher actions for the samples that need them, once per rollout. The teacher is a TorchScript gearbox with data-dependent branches:
        called inside every GPU minibatch it re-optimised for minutes, so it runs here, in chunks, on a bounded random subset."""
        ro.t1_ok.zero_()
        if self.teacher is None or C.DISTILL_COEF <= 0.0:
            return
        n = ro.rewards.numel()
        obs = ro.obs.reshape(n, -1)
        last = obs.reshape(n, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1, :]
        speed = ro.aux["vel"].reshape(n, 3)[:, :2].norm(dim=1)
        idx = ((last[:, 0] < C.DISTILL_V_MAX) & (speed <= C.DISTILL_ACTUAL_MAX)).nonzero(as_tuple=True)[0]
        if idx.numel() > C.DISTILL_MAX_SAMPLES:
            idx = idx[torch.randperm(idx.numel(), device=idx.device)[:C.DISTILL_MAX_SAMPLES]]
        t1, ok = ro.t1.reshape(n, 16), ro.t1_ok.reshape(n)
        for s in range(0, idx.numel(), 8192):
            sl = idx[s:s + 8192]
            t1[sl] = self.teacher(obs[sl])
            ok[sl] = 1.0

    def update(self, ro: Rollout) -> dict[str, float]:
        self.n_updates = getattr(self, "n_updates", 0) + 1
        actor_on = 0.0 if self.n_updates <= C.CRITIC_WARMUP_ITERS else 1.0   # warm-up: the stale critic catches up before the policy moves
        keys = ("surrogate", "value", "entropy", "kl", "sym", "anchor", "distill", "distill2", "est_vel", "est_slip", "est_contact",
                "est_env", "est_terrain", "est_phase", "phase_err_deg", "phase_labeled_frac")
        stats = {k: 0.0 for k in keys}
        n = 0
        for b in ro.minibatches():
            # ---------------- PPO (actor + critic) ----------------
            dist = self.ac.distribution(b["obs"], b["phase_in"])
            log_prob = dist.log_prob(b["actions"]).sum(-1)
            entropy = dist.entropy().sum(-1).mean()
            with torch.no_grad():
                mu, sigma = dist.mean, dist.stddev
                kl = (torch.log(sigma / b["sigma"]) + (b["sigma"].square() + (b["mu"] - mu).square()) / (2.0 * sigma.square()) - 0.5).sum(-1).mean()
                if actor_on == 0.0:
                    pass                      # warm-up: the policy is not moving, so its KL says nothing about the step size
                elif kl > 2.0 * C.DESIRED_KL:
                    self.lr = max(C.LR_MIN, self.lr / 1.5)
                elif 0.0 < kl < 0.5 * C.DESIRED_KL:
                    self.lr = min(C.LR_MAX, self.lr * 1.5)
                for g in self.opt.param_groups:
                    g["lr"] = self.lr

            ratio = torch.exp(log_prob - b["log_probs"])
            adv = b["advantages"]
            surrogate = -torch.min(ratio * adv, torch.clamp(ratio, 1 - C.CLIP_PARAM, 1 + C.CLIP_PARAM) * adv).mean()
            value_loss = (self.ac.value(b["critic_obs"]) - b["returns"]).square().mean()

            # mirror: (left <-> right) is the same gait half a cycle later, so the phase flips sign
            m_obs = mirror_obs(b["obs"])
            with torch.no_grad():
                m_target = mirror_actions(dist.mean)
            sym_loss = F.mse_loss(self.ac.mean_action(m_obs, -b["phase_in"]), m_target)

            # parent anchor: below ANCHOR_V_MAX the rolling band stays what it was
            anchor_loss = torch.zeros((), device=b["obs"].device)
            if self.parent is not None:
                with torch.no_grad():
                    target = self.parent(b["obs"])
                    frames = b["obs"].reshape(-1, C.HISTORY_LEN, C.ONE_STEP_OBS)
                    cmd_vx = frames[:, -1, 0]
                    settled = (frames[:, :, 0] - cmd_vx[:, None]).abs().amax(dim=1) <= C.ANCHOR_COMMAND_TOL
                    slow = b["aux_vel"][:, :2].norm(dim=1) <= C.ANCHOR_MAX_ACTUAL_SPEED
                    straight_a = (frames[:, -1, 1].abs() < 0.05) & (frames[:, -1, 2].abs() < 0.05)   # never copy a parent that does not turn while a turn is commanded
                    gate = ((cmd_vx < C.ANCHOR_V_MAX) & settled & slow & straight_a & (b["advantages"] < C.ANCHOR_ADV_THRESHOLD)).float().unsqueeze(-1)
                anchor_loss = (gate * (dist.mean - target).square()).mean()

            # distillation: below DISTILL_V_MAX the one network copies the teacher's action, so no gearbox is needed at deploy
            distill_loss = torch.zeros((), device=b["obs"].device)
            if self.teacher is not None and C.DISTILL_COEF > 0.0:
                fr_d = b["obs"].reshape(-1, C.HISTORY_LEN, C.ONE_STEP_OBS)[:, -1]
                straight_d = ((fr_d[:, 1].abs() < 0.05) & (fr_d[:, 2].abs() < 0.05)).float()   # the teacher is copied on straight commands only
                gate_d = (b["t1_ok"] * straight_d * (b["advantages"] < C.DISTILL_ADV_THRESHOLD).float()).unsqueeze(-1)   # labels exist only where cmd < DISTILL_V_MAX and the robot is really slow
                distill_loss = (gate_d * (dist.mean - b["t1"]).square()).mean()

            distill2_loss = torch.zeros((), device=b["obs"].device)
            if self.teacher2 is not None and C.DISTILL2_COEF > 0.0:
                with torch.no_grad():
                    frames_2 = b["obs"].reshape(-1, C.HISTORY_LEN, C.ONE_STEP_OBS)
                    cmd_vx2 = frames_2[:, -1, 0]
                    settled2 = (frames_2[:, :, 0] - cmd_vx2[:, None]).abs().amax(dim=1) <= C.DISTILL2_SETTLE_TOL
                    gate2 = ((cmd_vx2 >= C.DISTILL_V_MAX) & (frames_2[:, -1, 2].abs() < 0.05) & settled2
                             & (b["advantages"] < C.DISTILL_ADV_THRESHOLD)).float().unsqueeze(-1)
                    tgt2 = self.teacher2(b["obs"])
                distill2_loss = (gate2 * (dist.mean - tgt2).square()).mean()
            actor_loss = surrogate - C.ENTROPY_COEF * entropy + 2.0 * sym_loss + C.ANCHOR_COEF * anchor_loss + C.DISTILL_COEF * distill_loss + C.DISTILL2_COEF * distill2_loss
            loss = actor_on * actor_loss + C.VALUE_COEF * value_loss
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.ac.ac_parameters(), C.MAX_GRAD_NORM)
            self.opt.step()

            # ---------------- Estimator (supervised + mirror) ----------------
            def est_terms(obs, vel, slip, cont, terr, phase):
                p = self.ac.estimator.aux_predictions(obs)
                w = ((b["aux_alpha"] > 0.05) & (b["aux_phase_labeled"] > 0.5)).float().unsqueeze(-1)
                l_phase = (w * (p["phase"] - phase).square()).sum() / (2.0 * w.sum().clamp(min=1.0))
                terms = {"vel": F.mse_loss(p["vel"], vel), "slip": F.mse_loss(p["slip"], slip),
                         "contact": F.binary_cross_entropy_with_logits(p["contact_logits"], cont),
                         "env": F.mse_loss(p["env"], b["aux_env"]), "terrain": F.mse_loss(p["terrain"], terr), "phase": l_phase}
                return terms, p

            t0, p0 = est_terms(b["obs"], b["aux_vel"], b["aux_slip"], b["aux_contact"], b["aux_terrain"], b["aux_phase"])
            sw = [1, 0, 3, 2]
            t1, _ = est_terms(m_obs, b["aux_vel"] * torch.tensor([1., -1., 1.], device=b["obs"].device),
                              b["aux_slip"][..., sw], b["aux_contact"][..., sw], b["aux_terrain"][..., sw], -b["aux_phase"])
            est_loss = 0.5 * sum(C.EST_COEF[k] * (t0[k] + t1[k]) for k in t0)
            self.est_opt.zero_grad()
            est_loss.backward()
            if not bool(((b["aux_phase_labeled"] > 0.5) & (b["aux_alpha"] > 0.05)).any()):
                # No clock labels exist in a fully estimated-phase batch.
                # Do not update phase weights through Adam's residual momentum.
                for param in self.ac.phase_parameters():
                    param.grad = None
            nn.utils.clip_grad_norm_(self.ac.est_parameters() + self.ac.phase_parameters(), C.MAX_GRAD_NORM)
            self.est_opt.step()

            with torch.no_grad():
                w = (b["aux_alpha"] > 0.5) & (b["aux_phase_labeled"] > 0.5)
                if w.any():
                    a = torch.atan2(p0["phase"][w, 0], p0["phase"][w, 1]) - torch.atan2(b["aux_phase"][w, 0], b["aux_phase"][w, 1])
                    err = torch.rad2deg(torch.atan2(torch.sin(a), torch.cos(a)).abs().mean())
                else:
                    err = torch.zeros(())
            for k, v in (("surrogate", surrogate), ("value", value_loss), ("entropy", entropy), ("kl", kl), ("sym", sym_loss),
                         ("anchor", anchor_loss), ("distill", distill_loss), ("distill2", distill2_loss), ("est_vel", t0["vel"]), ("est_slip", t0["slip"]), ("est_contact", t0["contact"]),
                         ("est_env", t0["env"]), ("est_terrain", t0["terrain"]), ("est_phase", t0["phase"]), ("phase_err_deg", err),
                         ("phase_labeled_frac", (b["aux_phase_labeled"] > 0.5).float().mean())):
                stats[k] += float(v.detach())
            n += 1
        stats = {k: v / n for k, v in stats.items()}
        stats["lr"] = self.lr
        return stats
