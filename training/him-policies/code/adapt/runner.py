"""Runner mixin that wires the adaptation methods into an existing runner.

``make_runner_cls(base)`` returns ``class (AdaptRunnerMixin, base)``, so the
stack's own runner keeps doing everything it does (deploy descriptor, contract
checks, curriculum persistence, warm start); the mixin only:

1. discovers the obs layout from the built env and hands it to the actor;
2. for CTS, tags each env as teacher or student via an extra obs key; for
   DreamWaQ, tags each env with its AdaBoot draw the same way; for the MPC
   experts and the DAgger students, reads the robot parameters the
   reduced-order controller needs (``adapt.mpc.mpc_params``);
3. after every checkpoint, writes ``model_<N>.jit.pt`` — a TorchScript policy
   mapping the actor history to actions, which is what an evaluator that only
   understands stock MLPs or TorchScript can load.
"""

from __future__ import annotations

import copy
import os

import torch

from .actor import BOOT_MASK_KEY
from .layout import discover_layout
from .mpc import mpc_params

TEACHER_MASK_KEY = "teacher_mask"


class AdaptRunnerMixin:
    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        actor_cfg = train_cfg.get("actor", {})
        if "method" in actor_cfg:
            layout = discover_layout(env)
            groups = tuple(train_cfg.get("obs_groups", {}).get("actor", ("actor",)))
            if groups != ("actor",):
                raise ValueError(f"adapt methods expect the actor to read only the 'actor' group, got {groups}")
            actor_cfg["layout"] = layout
            print(
                f"[adapt] method={actor_cfg['method']} history={layout['history']} "
                f"frame={layout['frame_dim']} critic_terms={list(layout['critic_slices'])}"
            )
            method_cfg = actor_cfg.get("method_cfg") or {}
            if actor_cfg["method"] == "cts":
                self._tag_teacher_envs(env, float(method_cfg.get("teacher_frac", 0.75)))
            if actor_cfg["method"] == "dreamwaq" and method_cfg.get("adaboot", True):
                self._tag_adaboot(env)
            algo_cfg = train_cfg.get("algorithm", {})
            if actor_cfg["method"] == "expert" or "dagger" in str(algo_cfg.get("class_name", "")):
                params = mpc_params(env)
                print(f"[adapt] mpc: wheels {params['wheel_names']} radius {params['radius']:.3f} "
                      f"half track {params['half_track']:.3f} mass {params['mass']:.1f} kg")
                if actor_cfg["method"] == "expert":
                    actor_cfg["mpc_params"] = params
                else:
                    # Everything DAgger needs to rebuild its experts (copied before
                    # rsl_rl pops class names out of the actor cfg).
                    keep = ("hidden_dims", "activation", "obs_normalization", "distribution_cfg")
                    algo_cfg.setdefault("dagger", {}).update(
                        layout=layout, mpc_params=params, num_actions=env.num_actions,
                        expert_actor=copy.deepcopy({k: actor_cfg[k] for k in keep if k in actor_cfg}))
        super().__init__(env, train_cfg, log_dir, device, **kwargs)

    @staticmethod
    def _tag_adaboot(env) -> None:
        """DreamWaQ's AdaBoot (Nahrendra et al. 2023, Eq. 8) as a per-env obs flag.

        p_boot = 1 - tanh(CV(R)), with CV the coefficient of variation of the
        last ``num_envs`` finished episode returns. At every reset an env draws
        ``boot_mask ~ Bernoulli(p_boot)``: 1 = the policy sees the estimated
        velocity, 0 = the true one. Until a full batch of returns exists p_boot
        is 0 (the estimate is untrained at the start). Deployment has no mask
        and always uses the estimate.
        """
        n = env.num_envs
        dev = env.device
        mask = torch.zeros(n, 1, device=dev)
        ep_ret = torch.zeros(n, device=dev)
        returns = torch.zeros(n, device=dev)
        state = {"filled": 0, "head": 0, "p": 0.0}
        get_obs, step = env.get_observations, env.step

        def tagged_get_observations():
            obs = get_obs()
            obs[BOOT_MASK_KEY] = mask
            return obs

        def tagged_step(actions):
            obs, rew, dones, extras = step(actions)
            ep_ret.add_(rew.view(-1))
            done_ids = dones.view(-1).nonzero(as_tuple=False).squeeze(-1)
            if len(done_ids):
                k = min(len(done_ids), n)
                slots = (state["head"] + torch.arange(k, device=dev)) % n
                returns[slots] = ep_ret[done_ids[:k]]
                state["head"] = int((state["head"] + k) % n)
                state["filled"] = min(state["filled"] + k, n)
                ep_ret[done_ids] = 0.0
                if state["filled"] == n:
                    cv = returns.std() / returns.mean().abs().clamp(min=1e-6)
                    state["p"] = float(1.0 - torch.tanh(cv))
                mask[done_ids] = (torch.rand(len(done_ids), 1, device=dev) < state["p"]).float()
            if isinstance(extras.get("log"), dict):
                extras["log"]["Adapt/p_boot"] = torch.tensor(state["p"])
            obs[BOOT_MASK_KEY] = mask
            return obs, rew, dones, extras

        env.get_observations = tagged_get_observations
        env.step = tagged_step
        print("[adapt] dreamwaq: AdaBoot on (p_boot from the episode-return spread)")

    @staticmethod
    def _tag_teacher_envs(env, frac: float) -> None:
        """Add a fixed per-env teacher flag to every observation dict."""
        n = env.num_envs
        mask = torch.zeros(n, 1, device=env.device)
        mask[: int(round(frac * n))] = 1.0
        get_obs, step = env.get_observations, env.step

        def tagged_get_observations():
            obs = get_obs()
            obs[TEACHER_MASK_KEY] = mask
            return obs

        def tagged_step(actions):
            obs, rew, dones, extras = step(actions)
            obs[TEACHER_MASK_KEY] = mask
            return obs, rew, dones, extras

        env.get_observations = tagged_get_observations
        env.step = tagged_step
        print(f"[adapt] cts: {int(mask.sum())}/{n} envs in the teacher group")

    def save(self, path: str, infos=None) -> None:
        super().save(path, infos)
        policy = self.alg.get_policy()
        if not getattr(policy, "deployable", False):
            return
        try:
            module = torch.jit.script(policy.as_jit().to("cpu").eval())
            module.save(os.path.splitext(path)[0] + ".jit.pt")
        except Exception as e:  # noqa: BLE001 — a failed export must not kill training
            print(f"[adapt][WARN] TorchScript export failed for {path}: {e}")


def make_runner_cls(base: type) -> type:
    return type(f"Adapt{base.__name__}", (AdaptRunnerMixin, base), {})
