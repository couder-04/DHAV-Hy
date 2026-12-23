"""Runner for the DRACO v2 tasks.

Same as the setters' Dhav1wVelocityRunner (deploy-contract assert, deploy.yaml,
curriculum persistence) plus two warm-start abilities:

1. Width-adapting warm start. The v2 teacher's actor reads actor(360)+aux(12)
   and both v2 critics read critic(414)+aux(12). A donor with a narrower first
   layer is copied into the first columns and the new input columns start at
   ZERO, so at iteration 0 the network computes exactly the donor's function
   (the privileged inputs are ignored until PPO finds them useful). A wider
   donor (teacher -> student) is sliced to the student's columns.
2. RACE_KEEP_CURRICULUM=1 carries the donor's curriculum state into the new
   run (teacher -> overdrive teacher -> student), instead of restarting the
   difficulty ramp from its floor.
"""

from __future__ import annotations

import os
import tempfile

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import Dhav1wVelocityRunner


def adapt_state_dict(donor: dict, target: dict) -> tuple[dict, list[str]]:
    out, notes = {}, []
    for k, t in target.items():
        if k not in donor:
            out[k] = t.clone()
            notes.append(f"{k}: kept fresh (not in donor)")
            continue
        d = donor[k]
        if d.shape == t.shape:
            out[k] = d.clone()
        elif d.ndim == 2 and t.ndim == 2 and d.shape[0] == t.shape[0]:
            n = torch.zeros_like(t)
            c = min(d.shape[1], t.shape[1])
            n[:, :c] = d[:, :c]
            out[k] = n
            notes.append(f"{k}: {tuple(d.shape)} -> {tuple(t.shape)}")
        else:
            raise RuntimeError(f"cannot adapt {k}: donor {tuple(d.shape)} vs target {tuple(t.shape)}")
    return out, notes


def _install_nan_guard() -> None:
    """RACE_NAN_GUARD=1: replace rsl-rl's raise-on-NaN check by an in-place clean-up.
    The env's ``nan_state`` termination already resets a robot whose physics blew up
    (terminations run before the reset and before observations are computed), so
    what can still reach the runner is that robot's last reward / a stray value; it
    is zeroed and counted instead of killing a multi-hour run."""
    import rsl_rl.runners.on_policy_runner as opr

    if getattr(opr, "_race_nan_guard", False):
        return
    stats = {"steps": 0, "hits": 0}

    def guarded(obs, rewards, dones):
        bad = False
        for _, t in obs.items():
            if not torch.isfinite(t).all():
                bad = True
                torch.nan_to_num_(t, nan=0.0, posinf=100.0, neginf=-100.0)
        if not torch.isfinite(rewards).all():
            bad = True
            torch.nan_to_num_(rewards, nan=0.0, posinf=0.0, neginf=0.0)
        stats["steps"] += 1
        if bad:
            stats["hits"] += 1
            if stats["hits"] <= 20 or stats["hits"] % 100 == 0:
                print(f"[RaceRunner] non-finite env output cleaned (event {stats['hits']}, "
                      f"step {stats['steps']})", flush=True)

    opr.check_nan = guarded
    opr._race_nan_guard = True


if os.environ.get("RACE_NAN_GUARD") == "1":
    _install_nan_guard()


class RaceRunner(Dhav1wVelocityRunner):
    def _models(self):
        alg = self.alg
        actor = getattr(alg, "_raw_actor", None)
        critic = getattr(alg, "_raw_critic", None)
        return (alg.actor if actor is None else actor), (alg.critic if critic is None else critic)

    def warm_start(self, path: str) -> None:
        if not os.path.isfile(path):
            raise SystemExit(f"[ERROR] --warm_start: no such checkpoint: {path}")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        actor, critic = self._models()
        notes = []
        for key, model in (("actor_state_dict", actor), ("critic_state_dict", critic)):
            if key in ck:
                ck[key], n = adapt_state_dict(ck[key], {k: v.cpu() for k, v in model.state_dict().items()})
                notes += n
        if notes:
            print("[RaceRunner] width-adapted warm start:\n  " + "\n  ".join(notes))
            fd, tmp = tempfile.mkstemp(suffix=".pt", prefix="race_warm_")
            os.close(fd)
            torch.save(ck, tmp)
            try:
                super().warm_start(tmp)
            finally:
                os.remove(tmp)
        else:
            super().warm_start(path)
        xt = ck.get("xt_curriculum") or {}
        if os.environ.get("RACE_KEEP_CURRICULUM") == "1" and xt:
            self._restore_curriculum(xt)
            print("[RaceRunner] curriculum carried over from the donor")
