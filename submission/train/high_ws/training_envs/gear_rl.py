"""Learned gear selector (hierarchical PPO over frozen gait nets).

The PPO actor does NOT output joint targets. It outputs 3 logits, one per frozen gait net (roll, mid, sprint).
Each control step:
    logits = prior(cmd) + actor(obs360, w, z)           prior = PRIOR_GAIN * one-hot(speed band of the command)
    w_tgt  = softmax(BETA * logits)
    w     <- w + clamp(w_tgt - w, -SLEW, SLEW)            (same 10-step cross-fade rate as the hand-built switch)
    w_eff  = w with entries < W_EPS zeroed, renormalised  (lets the deployed module run only the active nets)
    action = sum_k w_eff[k] * net_k(obs360)
z is the 32-d latent of the sprint net's own 25-frame TCN encoder (a 0.5 s proprioceptive history summary).
The prior only sets the starting point; the last actor layer starts at zero, so iteration 0 is the
command-band rule and PPO learns every deviation from it (state-dependent up/down shifts, rough-ground
downshift, braking gear) from the task reward below.

Reward (per 20 ms step, own terms; the env's reward is ignored):
    + exp(-|vx - cx| / (0.5 + 0.1 cx))   forward speed tracking (cx = commanded vx; unreachable 11 m/s still
                                          ranks gears by speed)
    - 0.2 |vy - cy| - 0.1 |wz - cw|      lateral / yaw tracking
    - 1.0 (gx^2 + gy^2)                  body tilt
    - 1.0 * any self contact (> 1 N)
    - SW_COST * sum |w_t - w_{t-1}|      chatter
    - FALL_PEN on a non-timeout termination
Settings come from env vars GEAR_* so the launcher stays a plain command line.
"""

from __future__ import annotations

import os

import torch
from tensordict import TensorDict

from mjlab.rl import RslRlVecEnvWrapper

N_G = 3
Z_DIM = 32


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


class GearVecEnv(RslRlVecEnvWrapper):
    def __init__(self, env, clip_actions=None):
        super().__init__(env, clip_actions=None)
        dev = self.device
        nets = os.environ["GEAR_NETS"].split(",")  # roll,mid,sprint TorchScript paths
        assert len(nets) == N_G
        self.nets = [torch.jit.load(p, map_location=dev).eval() for p in nets]
        for n in self.nets:
            for p in n.parameters():
                p.requires_grad_(False)
        self.sprint = self.nets[2]
        self.v_lo = _f("GEAR_V_LO", 3.0)
        self.v_hi = _f("GEAR_V_HI", 8.0)
        self.prior_gain = _f("GEAR_PRIOR", 3.0)
        self.beta = _f("GEAR_BETA", 2.0)
        self.slew = _f("GEAR_SLEW", 0.1)
        self.w_eps = _f("GEAR_WEPS", 0.02)
        self.sw_cost = _f("GEAR_SW_COST", 0.2)
        self.fall_pen = _f("GEAR_FALL", 20.0)
        self.sc_pen = _f("GEAR_SC", 1.0)
        self.tilt_pen = _f("GEAR_TILT", 1.0)
        self.mid_cap = _f("GEAR_MID_CAP", 7.0)
        self.track_hi = _f("GEAR_TRACK_HI", 1.0)
        self.num_actions = N_G
        N = self.num_envs
        self.w = torch.zeros(N, N_G, device=dev)
        self.w[:, 0] = 1.0
        self.acts = torch.zeros(N, N_G, 16, device=dev)
        self.z = torch.zeros(N, Z_DIM, device=dev)
        self._log = {}
        self._cnt = 0
        obs = super().get_observations()
        self._prepare(obs)
        self.last_x = obs["actor"].clone()

    # ------------------------------------------------------------------ helpers
    @torch.no_grad()
    def _prepare(self, obs: TensorDict) -> None:
        x = obs["actor"]
        self.acts[:, 0] = self.nets[0](x)
        if self.mid_cap > 0.0:
            xm = x.clone()
            xm[:, 0:18:3] = torch.clamp(xm[:, 0:18:3], max=self.mid_cap)
            self.acts[:, 1] = self.nets[1](xm)
        else:
            self.acts[:, 1] = self.nets[1](x)
        self.acts[:, 2] = self.sprint(x)
        self.z = self.sprint.enc(self.sprint.ring)

    def _prior(self, x: torch.Tensor) -> torch.Tensor:
        cx = x[:, 15]
        band = (cx >= self.v_lo).long() + (cx >= self.v_hi).long()
        return self.prior_gain * torch.nn.functional.one_hot(band, N_G).float()

    def _augment(self, obs: TensorDict) -> TensorDict:
        extra = torch.cat((self.w, self.z), dim=1)
        obs["actor"] = torch.cat((obs["actor"], extra), dim=1)
        rob = self.unwrapped.scene["robot"].data
        obs["critic"] = torch.cat((obs["critic"], extra, rob.root_link_lin_vel_b, rob.root_link_ang_vel_b), dim=1)
        return obs

    def get_observations(self) -> TensorDict:
        obs = super().get_observations()
        return self._augment(obs)

    def reset(self):
        obs, extras = super().reset()
        self.w.zero_()
        self.w[:, 0] = 1.0
        self._prepare(obs)
        self.last_x = obs["actor"].clone()
        return self._augment(obs), extras

    # ------------------------------------------------------------------ step
    def step(self, actions: torch.Tensor):
        logits = actions[:, :N_G]
        u = self.unwrapped
        cmd = u.command_manager.get_command("twist")
        logits = logits + self._prior(self.last_x)
        w_tgt = torch.softmax(self.beta * logits, dim=1)
        w_old = self.w
        w = w_old + torch.clamp(w_tgt - w_old, -self.slew, self.slew)
        w = torch.clamp(w, 0.0, 1.0)
        w = torch.where(w < self.w_eps, torch.zeros_like(w), w)
        w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
        self.w = w
        a = (w.unsqueeze(2) * self.acts).sum(dim=1)

        obs_dict, _rew, terminated, truncated, extras = self.env.step(a)
        obs = TensorDict(obs_dict, batch_size=[self.num_envs])
        dones = terminated | truncated

        # ---- reward
        rob = u.scene["robot"].data
        v = rob.root_link_lin_vel_b
        wv = rob.root_link_ang_vel_b
        g = rob.projected_gravity_b
        cx = cmd[:, 0]
        r_track = torch.exp(-(v[:, 0] - cx).abs() / (0.5 + 0.1 * cx.abs()))
        r_track = r_track * (1.0 + (self.track_hi - 1.0) * (cx > 6.0).float())
        r_lat = -0.2 * (v[:, 1] - cmd[:, 1]).abs() - 0.1 * (wv[:, 2] - cmd[:, 2]).abs()
        r_tilt = -self.tilt_pen * (g[:, 0] ** 2 + g[:, 1] ** 2)
        try:
            fh = u.scene["self_collision"].data.force_history
            sc = (torch.norm(fh, dim=-1) > 1.0).flatten(1).any(dim=1).float()
        except Exception:  # noqa: BLE001
            sc = torch.zeros_like(cx)
        r_sw = -self.sw_cost * (w - w_old).abs().sum(dim=1)
        fall = terminated & ~truncated
        rew = r_track + r_lat + r_tilt - self.sc_pen * sc + r_sw - self.fall_pen * fall.float()
        rew = torch.nan_to_num(rew, nan=0.0, posinf=0.0, neginf=-self.fall_pen)

        # ---- reset gear state of finished episodes, then compute expert actions for the new obs
        if dones.any():
            self.w[dones] = torch.tensor([1.0, 0.0, 0.0], device=self.device)
        self._prepare(obs)
        self.last_x = obs["actor"].clone()

        # ---- logging
        lg = extras.setdefault("log", {})
        lg["Gear/w_roll"] = float(w[:, 0].mean())
        lg["Gear/w_mid"] = float(w[:, 1].mean())
        lg["Gear/w_sprint"] = float(w[:, 2].mean())
        lg["Gear/r_track"] = float(r_track.mean())
        lg["Gear/fall_rate"] = float(fall.float().mean())
        lg["Gear/sc_rate"] = float(sc.mean())
        lg["Gear/vx"] = float(v[:, 0].mean())
        lg["Gear/cx"] = float(cx.mean())
        hi = cx > 8.0
        if hi.any():
            lg["Gear/vx_at_cmd_hi"] = float(v[hi, 0].mean())
        if not self.cfg.is_finite_horizon:
            extras["time_outs"] = truncated
        return self._augment(obs), rew, dones.to(dtype=torch.long), extras


def install() -> None:
    """Patch mjlab's train entry to use GearVecEnv, a small actor, and a zero-init last layer."""
    import mjlab.scripts.train as MT

    MT.RslRlVecEnvWrapper = GearVecEnv

    import importlib

    pkg = os.environ.get("TEACHER_PKG", "rlpkg")
    runner_mod = importlib.import_module(f"{pkg}.mjlab.rl.runner")
    Runner = runner_mod.rlpOnPolicyRunner
    orig_init = Runner.__init__

    def init_gear(self, env, train_cfg, log_dir=None, device="cpu", **kw):
        hd = tuple(int(h) for h in os.environ.get("GEAR_HIDDEN", "128,64").split(","))
        train_cfg["actor"]["hidden_dims"] = hd
        train_cfg["actor"]["obs_normalization"] = True
        train_cfg["critic"]["obs_normalization"] = True
        dc = dict(train_cfg["actor"].get("distribution_cfg") or {})
        dc["init_std"] = _f("GEAR_INIT_STD", 1.0)
        train_cfg["actor"]["distribution_cfg"] = dc
        alg = train_cfg["algorithm"]
        alg["entropy_coef"] = _f("GEAR_ENT", 0.003)
        alg["gamma"] = _f("GEAR_GAMMA", 0.99)
        alg["learning_rate"] = _f("GEAR_LR", 3e-4)
        alg.pop("symmetry_cfg", None)
        print(
            f"[gear] actor {hd}, init_std {dc['init_std']}, ent {alg['entropy_coef']}, gamma {alg['gamma']}", flush=True
        )
        orig_init(self, env, train_cfg, log_dir=log_dir, device=device, **kw)

    Runner.__init__ = init_gear

    def ws_gear(self, path: str) -> None:
        lin = [m for m in self.alg.actor.modules() if isinstance(m, torch.nn.Linear) and m.out_features == N_G]
        if lin and not os.environ.get("GEAR_INIT_CKPT", "").strip():
            with torch.no_grad():
                lin[-1].weight.zero_()
                lin[-1].bias.zero_()
            print("[gear] actor last layer zeroed: iteration 0 = command-band prior", flush=True)
        init = os.environ.get("GEAR_INIT_CKPT", "").strip()
        if init:
            ck = torch.load(init, map_location=self.device, weights_only=False)
            self.alg.actor.load_state_dict(ck["actor_state_dict"])
            if "critic_state_dict" in ck:
                self.alg.critic.load_state_dict(ck["critic_state_dict"])
            with torch.no_grad():
                self.alg.actor.distribution.std_param.fill_(_f("GEAR_INIT_STD", 0.2))
            print(f"[gear] actor loaded from {init} (critic fresh: {'critic_state_dict' not in ck})", flush=True)

    Runner.warm_start = ws_gear
