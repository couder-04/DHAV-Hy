"""NaN/Inf guard for training (``train.nan_guard``).

``NanGuardEnv`` wraps the rsl_rl vec env (mjlab ``RslRlVecEnvWrapper``). On every ``step`` and
``get_observations`` it finds the envs whose observations (every group: actor, critic, ...),
reward or done are non-finite (or obs beyond ``obs_abs_max``), and:

- zeroes their observations and reward, marks them done (not a time-out, so there is no
  bootstrap from a bad value) and resets them in the simulator;
- replaces non-finite actions going in with 0 (``nan_to_num``; finite actions are untouched,
  the wrapper's own ``clip_actions`` still applies).

Counts stay on the device and are read once per iteration (``take_counts``), which the
metrics hook writes to ``train/metrics.jsonl`` (``nan_envs``, ``nan_env_frac``, ...). The only
per-step host sync is the ``nonzero`` that finds the envs to reset.

``stop_check(frac)`` says when ``nan_guard_max_frac`` was exceeded for
``nan_guard_patience`` iterations in a row; training then stops early ("unstable: ...") and
exports the last good policy.
"""

from __future__ import annotations

import math
from typing import Any

DEFAULTS = {"nan_guard": True, "nan_guard_max_frac": 0.05, "nan_guard_patience": 3,
            "nan_guard_obs_abs_max": 1e6, "nan_guard_reset": True}
COUNTERS = ("nan_envs", "nan_obs_envs", "nan_reward_envs", "nan_done_envs", "nan_action_envs")


class NanGuardStop(RuntimeError):
    """Too many non-finite env-steps for too long: stop training, keep the last good policy."""


def guard_config(cfg_train: dict | None, exp: dict | None) -> dict:
    """Defaults < config ``train:`` < experiment ``train:``."""
    out = dict(DEFAULTS)
    for src in (cfg_train or {}, (exp or {}).get("train") or {}):
        out.update({k: v for k, v in src.items() if k in DEFAULTS and v is not None})
    out["nan_guard"] = bool(out["nan_guard"])
    out["nan_guard_max_frac"] = float(out["nan_guard_max_frac"])
    out["nan_guard_patience"] = max(1, int(out["nan_guard_patience"]))
    out["nan_guard_obs_abs_max"] = float(out["nan_guard_obs_abs_max"] or math.inf)
    return out


def _rows_bad(t, n: int, abs_max: float):
    """Bool [n]: rows of ``t`` (leading dim n) with a non-finite (or huge) value."""
    import torch
    if not isinstance(t, torch.Tensor) or not t.is_floating_point() or t.ndim == 0 or t.shape[0] != n:
        return None
    f = t.reshape(n, -1)
    if math.isfinite(abs_max):  # one pass: NaN and +-Inf compare False too
        return ~(f.abs() <= abs_max).all(dim=1)
    return ~torch.isfinite(f).all(dim=1)


def _groups(obs):
    if hasattr(obs, "keys"):
        return list(obs.keys())
    return None


class NanGuardEnv:
    """Transparent proxy around a vec env (attribute reads/writes go to the wrapped env)."""

    _own = ("_g_env", "_g_cfg", "_g_counts", "_g_steps", "_g_streak", "_g_total", "_g_total_steps",
            "_g_reset_warned", "_g_warned", "_g_last_n")

    def __init__(self, env, cfg: dict | None = None):
        object.__setattr__(self, "_g_env", env)
        object.__setattr__(self, "_g_cfg", {**DEFAULTS, **(cfg or {})})
        object.__setattr__(self, "_g_counts", None)
        object.__setattr__(self, "_g_steps", 0)
        object.__setattr__(self, "_g_streak", 0)
        object.__setattr__(self, "_g_total", dict.fromkeys(COUNTERS, 0))
        object.__setattr__(self, "_g_total_steps", 0)
        object.__setattr__(self, "_g_reset_warned", False)
        object.__setattr__(self, "_g_warned", False)
        object.__setattr__(self, "_g_last_n", 0)

    # -- proxy
    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_g_env"), name)

    def __setattr__(self, name, value):
        if name in NanGuardEnv._own:
            object.__setattr__(self, name, value)
        else:
            setattr(self._g_env, name, value)

    @property
    def unwrapped(self):
        return getattr(self._g_env, "unwrapped", self._g_env)

    def _n(self, like=None) -> int:
        n = getattr(self._g_env, "num_envs", None)
        if n is None and like is not None:
            t = like[next(iter(like.keys()))] if hasattr(like, "keys") else like
            n = t.shape[0]
        return int(n or 0)

    def _acc(self, idx: int, bad) -> None:
        import torch
        if self._g_counts is None:
            object.__setattr__(self, "_g_counts", torch.zeros(len(COUNTERS), device=bad.device))
        self._g_counts[idx] += bad.sum()

    # -- sanitising
    def _obs_bad(self, obs, n: int):
        amax = float(self._g_cfg["nan_guard_obs_abs_max"])
        keys = _groups(obs)
        if keys is None:
            return _rows_bad(obs, n, amax)
        bad = None
        for k in keys:
            b = _rows_bad(obs[k], n, amax)
            if b is not None:
                bad = b if bad is None else bad | b
        return bad

    @staticmethod
    def _fill_obs(obs, bad, n: int):
        """Zero the rows ``bad`` in every obs group."""
        import torch
        keys = _groups(obs)
        if keys is None:
            return obs.masked_fill(bad.view(n, *([1] * (obs.ndim - 1))), 0.0).nan_to_num(0.0, 0.0, 0.0)
        for k in keys:
            t = obs[k]
            if isinstance(t, torch.Tensor) and t.is_floating_point() and t.ndim and t.shape[0] == n:
                obs[k] = t.masked_fill(bad.view(n, *([1] * (t.ndim - 1))), 0.0).nan_to_num(0.0, 0.0, 0.0)
        return obs

    def _reset(self, ids) -> None:
        if not self._g_cfg.get("nan_guard_reset", True):
            return
        base = self.unwrapped
        try:
            if hasattr(base, "_reset_idx"):
                base._reset_idx(ids)
                scene = getattr(base, "scene", None)
                if scene is not None and hasattr(scene, "write_data_to_sim"):
                    scene.write_data_to_sim()
                sim = getattr(base, "sim", None)
                if sim is not None and hasattr(sim, "forward"):
                    sim.forward()
            elif hasattr(base, "reset"):
                base.reset(env_ids=ids)
        except Exception as e:  # noqa: BLE001 - the env is still marked done; it resets on its own later
            if not self._g_reset_warned:
                print(f"[xfarm][warn] nan_guard: could not reset bad envs ({type(e).__name__}: {e})")
                object.__setattr__(self, "_g_reset_warned", True)

    def get_observations(self):
        obs = self._g_env.get_observations()
        n = self._n(obs)
        bad = self._obs_bad(obs, n)
        if bad is not None and bool(bad.any()):
            self._acc(1, bad)
            obs = self._fill_obs(obs, bad, n)
        return obs

    def step(self, actions):
        import torch
        bad_a = None
        if isinstance(actions, torch.Tensor) and actions.is_floating_point():
            bad_a = ~torch.isfinite(actions.reshape(actions.shape[0], -1)).all(dim=1)
            actions = torch.nan_to_num(actions, nan=0.0, posinf=0.0, neginf=0.0)  # cheap, no sync
        out = self._g_env.step(actions)
        obs, rew, dones, extras = out[0], out[1], out[2], out[3] if len(out) > 3 else {}
        n = self._n(rew)
        self._g_last_n = n
        bad_o = self._obs_bad(obs, n)
        bad = bad_o if bad_o is not None else torch.zeros(n, dtype=torch.bool, device=rew.device)
        if bad_a is not None and bad_a.shape[0] != n:
            bad_a = None
        bad_r = _rows_bad(rew, n, math.inf)
        if bad_r is not None:
            bad = bad | bad_r
        bad_d = _rows_bad(dones, n, math.inf) if torch.is_floating_point(dones) else None
        if bad_d is not None:
            bad = bad | bad_d
        if bad_a is not None and bad_a.shape[0] == n:
            bad = bad | bad_a
        self._g_steps += 1
        ids = bad.nonzero(as_tuple=False).flatten()  # the one per-step host sync
        if ids.numel() == 0:  # clean step: nothing to rewrite
            return out
        self._acc(0, bad)
        for i, b in ((1, bad_o), (2, bad_r), (3, bad_d), (4, bad_a)):
            if b is not None:
                self._acc(i, b)
        obs = self._fill_obs(obs, bad, n)
        rew = torch.where(bad.view(n, *([1] * (rew.ndim - 1))), torch.zeros_like(rew), rew)
        if bad_d is not None:
            dones = torch.nan_to_num(dones, nan=1.0, posinf=1.0, neginf=1.0)
        dones = torch.where(bad.view(n, *([1] * (dones.ndim - 1))), torch.ones_like(dones), dones)
        if isinstance(extras, dict) and isinstance(extras.get("time_outs"), torch.Tensor):
            to = extras["time_outs"]
            extras["time_outs"] = torch.where(bad.view(n, *([1] * (to.ndim - 1))), torch.zeros_like(to), to)
        self._reset(ids)
        return (obs, rew, dones, extras, *out[4:])

    # -- per-iteration accounting
    def take_counts(self) -> dict:
        """Counts since the last call (one device->host read), then reset them."""
        n, steps = self._n() or self._g_last_n, self._g_steps
        vals = [0] * len(COUNTERS)
        if self._g_counts is not None:
            vals = [int(v) for v in self._g_counts.tolist()]
            self._g_counts.zero_()
        object.__setattr__(self, "_g_steps", 0)
        row = dict(zip(COUNTERS, vals))
        row["nan_env_frac"] = round(vals[0] / (n * steps), 6) if steps and n else 0.0
        for k, v in zip(COUNTERS, vals):
            self._g_total[k] += v
        object.__setattr__(self, "_g_total_steps", self._g_total_steps + steps * n)
        if vals[0]:
            print(f"[xfarm][warn] nan_guard: {vals[0]} non-finite env-steps "
                  f"({100 * row['nan_env_frac']:.2f} %; obs {vals[1]}, reward {vals[2]}, done {vals[3]}, "
                  f"action {vals[4]}); sanitised and reset")
        return row

    def stop_check(self, frac: float) -> str | None:
        """Reason to stop when ``frac`` > max_frac for ``patience`` iterations in a row."""
        mx, pat = float(self._g_cfg["nan_guard_max_frac"]), int(self._g_cfg["nan_guard_patience"])
        object.__setattr__(self, "_g_streak", self._g_streak + 1 if frac > mx else 0)
        if self._g_streak >= pat:
            return (f"unstable: NaN in {100 * frac:.1f}% of envs (> {100 * mx:g}% for {pat} iterations in a row)")
        return None

    def totals(self) -> dict:
        t = dict(self._g_total)
        s = self._g_total_steps
        t["nan_env_frac"] = round(t["nan_envs"] / s, 6) if s else 0.0
        t["env_steps"] = s
        return t


# -- policy weights

def policy_modules(runner) -> list:
    """The nn.Modules of an rsl_rl runner's algorithm (actor/critic/policy...)."""
    import torch
    alg = getattr(runner, "alg", None)
    out, seen = [], set()
    for name in ("actor", "critic", "policy", "actor_critic"):
        m = getattr(alg, name, None)
        if isinstance(m, torch.nn.Module) and id(m) not in seen:
            seen.add(id(m))
            out.append((name, m))
    return out


def module_finite(m) -> bool:
    import torch
    ts = [*m.parameters(), *m.buffers()]
    ts = [t for t in ts if t.is_floating_point()]
    if not ts:
        return True
    return bool(torch.stack([torch.isfinite(t).all() for t in ts]).all())


def params_finite(runner) -> bool:
    return all(module_finite(m) for _n, m in policy_modules(runner))


def snapshot(runner) -> dict:
    return {n: {k: v.detach().clone() for k, v in m.state_dict().items()} for n, m in policy_modules(runner)}


def restore(runner, snap: dict) -> None:
    for n, m in policy_modules(runner):
        if n in snap:
            m.load_state_dict(snap[n])


def guard_save(runner) -> None:
    """Never write a checkpoint with non-finite weights (``runner.save`` becomes a no-op then)."""
    orig = runner.save
    if getattr(orig, "_xfarm_guarded", False):
        return

    def save(path, *a, **k):
        if not params_finite(runner):
            print(f"[xfarm][warn] not saving {path}: policy weights are non-finite (NaN/Inf)")
            return None
        return orig(path, *a, **k)
    save._xfarm_guarded = True
    runner.save = save


def checkpoint_finite(path) -> bool:
    import torch
    try:
        d = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception:  # noqa: BLE001
        return False

    def walk(x) -> bool:
        if isinstance(x, torch.Tensor):
            return not x.is_floating_point() or bool(torch.isfinite(x).all())
        if isinstance(x, dict):
            return all(walk(v) for k, v in x.items() if "optimizer" not in str(k))
        if isinstance(x, (list, tuple)):
            return all(walk(v) for v in x)
        return True
    return walk(d)
