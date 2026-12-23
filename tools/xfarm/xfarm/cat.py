"""xfarm 3.0: CaT, Constraints as Terminations (Chane-Sane et al. 2024, arXiv:2403.18765).

Ported from the team's DRACO race PPO, with the gate in mind:

  constraints c_i >= 0 per step (``CatProbe``, a reward slot that returns 0):
    torque   starter-kit torque_reserve shoulder on ALL 16 joints (DRACO: legs only, u0 0.90);
             u0 0.75 < the suite gate's 0.80, so start-up wheel saturation is constrained
    jvel     joint-speed reserve above 0.85 of the limit (legs)
    selfcol  self-contact sensors firing (needs gate_terms.self_collision)
    tilt     tilt above 0.6 rad
    angrate  roll / pitch rate above 4 rad/s
    jlimit   leg joint-position limit excess
  termination probability (``CatPPO``)
    c_max_i <- max(tau c_max_i + (1 - tau) max_batch c_i, 1e-3)
    delta    = max_i p_i clip(c_i / c_max_i, 0, 1),   p ramps p_start -> p_end over ramp_iters
    dones   := max(dones, delta)          (the future is discounted by 1 - delta)
    reward  := reward (1 - delta) where reward > 0

config.yaml:
    cat: {enabled: true, torque_u0: 0.75, p_start: [...], p_end: [...], ramp_iters: 1500}
    cat: {enabled: true, base: him}   # CaT on top of xfarm.him_ppo:HIMPPO (actor: HIMActor)

Warm start (``warm_start: {checkpoint: path, critic_iters: 200, lr: 3e-4}``): new reward terms change
the return scale, so a loaded critic's TD targets are wrong and its first advantages can push a
good actor off course. For the first ``critic_iters`` updates only the critic learns: the actor and
its std are restored after each update and the adaptive learning rate is held. Works without CaT.
"""

from __future__ import annotations

from typing import Any

NAMES = ("torque", "jvel", "selfcol", "tilt", "angrate", "jlimit")
DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "torque_u0": 0.75,
    "jvel_u0": 0.85,
    "tilt0": 0.6,
    "rate0": 4.0,
    "p_start": (0.02, 0.02, 0.10, 0.10, 0.02, 0.02),
    "p_end": (0.25, 0.25, 0.90, 0.50, 0.25, 0.25),
    "ramp_iters": 1500,
    "tau": 0.97,
    "critic_iters": 0,
    "base": "ppo",
}
LEG_JOINTS = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")


def settings(exp: dict) -> dict[str, Any]:
    raw = exp.get("cat") or {}
    raw = {"enabled": True} if raw is True else raw
    return {**DEFAULTS, **raw}


def cat_delta(c, c_max, p):
    """delta = max_i p_i clip(c_i / c_max_i, 0, 1) for c [B, K]."""
    return ((c / c_max).clamp(0.0, 1.0) * p).max(dim=1).values


# ----------------------------------------------------------------------------- probe
class CatProbe:
    """Reward slot that publishes ``env._xfarm_cons`` [B, 6] and returns 0."""

    def __init__(self, cfg, env):
        self.torque_reserve = cfg.params["torque_reserve"]
        self.jvel_reserve = cfg.params.get("joint_velocity_reserve")

    def __call__(self, env, torque_reserve=None, joint_velocity_reserve=None, all_cfg=None, leg_cfg=None,
                 self_sensors=(), torque_u0=0.75, jvel_u0=0.85, tilt0=0.6, rate0=4.0):
        import torch
        from mjlab.envs.mdp.rewards import joint_pos_limits
        asset = env.scene["robot"]
        n = env.num_envs
        c_tq = self.torque_reserve(env, u0=torque_u0, asset_cfg=all_cfg)
        c_jv = (self.jvel_reserve(env, u0=jvel_u0, asset_cfg=leg_cfg, max_excess=1.0)
                if self.jvel_reserve is not None else torch.zeros(n, device=env.device))
        c_sc = torch.zeros(n, device=env.device)
        for name in self_sensors:
            c_sc += (env.scene[name].data.found > 0).any(-1).float()
        g = asset.data.projected_gravity_b
        c_tilt = (torch.acos(torch.clamp(-g[:, 2], -1.0, 1.0)) - tilt0).clamp(min=0.0)
        c_rate = (torch.norm(asset.data.root_link_ang_vel_b[:, :2], dim=1) - rate0).clamp(min=0.0)
        c_jl = joint_pos_limits(env, asset_cfg=leg_cfg)
        env._xfarm_cons = torch.nan_to_num(torch.stack([c_tq, c_jv, c_sc, c_tilt, c_rate, c_jl], 1),
                                           nan=0.0, posinf=10.0)
        return torch.zeros(n, device=env.device)


def apply_warm_start(agent_cfg: Any, exp: dict) -> list[str]:
    """Switch to CatPPO for the critic warm-up and set the fine-tuning learning rate."""
    w = exp.get("warm_start") or {}
    if not w.get("checkpoint"):
        return []
    cls = globals().get("CatPPO") or __getattr__("CatPPO")
    cls.CFG = {**settings(exp), **cls.CFG, "critic_iters": int(w.get("critic_iters", 200))}
    agent_cfg.algorithm.class_name = "xfarm.cat:CatPPO"
    agent_cfg.algorithm.learning_rate = float(w.get("lr", 3e-4))
    return []


def apply_cat(env_cfg: Any, agent_cfg: Any, exp: dict) -> list[str]:
    """Add the probe and switch the algorithm to CatPPO (in place). Call after gate_terms."""
    s = settings(exp)
    if not s["enabled"]:
        return []
    try:
        from mjlab.managers.reward_manager import RewardTermCfg
        from mjlab.managers.scene_entity_config import SceneEntityCfg
    except Exception as e:  # noqa: BLE001
        return [f"cat: mjlab unavailable ({type(e).__name__}); not enabled"]
    from .gate_terms import _starter_term
    rew = env_cfg.rewards
    try:
        tr = _starter_term(rew, "torque_reserve")
    except LookupError as e:
        return [f"cat: {e}; not enabled"]
    try:
        jv = _starter_term(rew, "joint_velocity_reserve")
    except LookupError:
        jv = None
    sc = rew.get("self_collision")
    sensors = tuple(sc.params["sensor_names"]) if sc is not None else ()
    warn = [] if sensors else ["cat: no self-collision sensors (enable gate_terms.self_collision)"]
    rew["cat_probe"] = RewardTermCfg(func=CatProbe, weight=1.0, params={
        "torque_reserve": tr, "joint_velocity_reserve": jv,
        "all_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
        "leg_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS),
        "self_sensors": sensors, "torque_u0": float(s["torque_u0"]), "jvel_u0": float(s["jvel_u0"]),
        "tilt0": float(s["tilt0"]), "rate0": float(s["rate0"])})
    name = "CatHimPPO" if s["base"] == "him" else "CatPPO"
    cls = globals().get(name) or __getattr__(name)
    cls.CFG = {**cls.CFG, **s}
    agent_cfg.algorithm.class_name = f"xfarm.cat:{name}"
    return warn


# ----------------------------------------------------------------------------- PPO
def _make_cat_ppo(base=None):
    from rsl_rl.algorithms import PPO
    import torch

    class CatPPO(base or PPO):
        CFG: dict = dict(DEFAULTS)

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            s = {**DEFAULTS, **self.CFG}
            self.storage.dones = torch.zeros_like(self.storage.dones, dtype=torch.float32)  # fractional dones
            self.cat_cmax = torch.ones(len(NAMES), device=self.device)
            self.cat_p0 = torch.tensor(s["p_start"], device=self.device, dtype=torch.float32)
            self.cat_p1 = torch.tensor(s["p_end"], device=self.device, dtype=torch.float32)
            self.cat_tau, self.cat_ramp, self.cat_iters = float(s["tau"]), int(s["ramp_iters"]), 0
            self.critic_left = int(s["critic_iters"])
            self.uenv = None

        @staticmethod
        def construct_algorithm(obs, env, cfg, device):
            alg = PPO.construct_algorithm(obs, env, cfg, device)
            alg.uenv = getattr(env, "unwrapped", env)
            return alg

        def cat_p(self):
            u = min(1.0, self.cat_iters / max(1, self.cat_ramp))
            return self.cat_p0 + (self.cat_p1 - self.cat_p0) * u

        def process_env_step(self, obs, rewards, dones, extras):
            cons = getattr(self.uenv, "_xfarm_cons", None)
            if cons is not None and cons.shape[-1] == len(NAMES):
                c = cons.to(self.device).float()
                self.cat_cmax = torch.maximum(self.cat_tau * self.cat_cmax + (1 - self.cat_tau) * c.max(0).values,
                                              torch.full_like(self.cat_cmax, 1e-3))
                delta = cat_delta(c, self.cat_cmax, self.cat_p())
                rewards = rewards.to(self.device)
                rewards = torch.where(rewards > 0, rewards * (1.0 - delta), rewards)
                dones = torch.maximum(dones.to(self.device).float(), delta)
                extras.setdefault("log", {})["Cat/delta_mean"] = float(delta.mean())
            super().process_env_step(obs, rewards, dones, extras)

        def update(self):
            self.cat_iters += 1
            if self.critic_left <= 0:
                return super().update()
            self.critic_left -= 1                      # critic warm-up: the actor stays as loaded
            keep = {k: v.clone() for k, v in self.actor.state_dict().items()}
            lr = self.learning_rate
            out = super().update()
            self.actor.load_state_dict(keep)
            self.learning_rate = lr
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            return out

    return CatPPO


def __getattr__(name):  # CatPPO is built lazily (rsl_rl only on training machines)
    if name == "CatPPO":
        cls = _make_cat_ppo()
        globals()["CatPPO"] = cls
        return cls
    if name == "CatHimPPO":  # HIM update + CaT dones; HIM reads no dones, so fractions are safe
        from .him_ppo import HIMPPO
        cls = _make_cat_ppo(HIMPPO)
        globals()["CatHimPPO"] = cls
        return cls
    raise AttributeError(name)
