"""Per-iteration training metrics (spec section 1) and a health summary.

``instrument(runner, log_dir, exp)`` wraps ``runner.alg.update`` and
``runner.logger.log`` of an rsl_rl ``OnPolicyRunner`` (no rsl_rl changes) and
appends one JSON line per iteration to ``<log_dir>/metrics.jsonl``:

- ``reward/<term>``: mean episode reward per term; ``tracking_share``: share of
  the ``track*`` terms in the summed positive terms (healthy 0.6-0.8)
- ``termination/<cause>``, ``curriculum/<name>``, ``env_metric/<name>``: the
  task's own episode extras (termination causes, curriculum state)
- ``achieved/{speed_mps,tilt_deg,cot}``: an end-of-rollout snapshot of the robots
- ``explained_variance``, ``rms_return_minus_value``, ``td_error_rms``,
  ``adv_std``/``adv_p05``/``adv_p95``, ``done_rate``: from the rollout storage
- ``kl``, ``clip_fraction``, ``max_ratio``, ``grad_norm``: measured on one
  mini-batch right after the update (old policy = rollout policy), so they are a
  per-iteration diagnostic, not the per-epoch value
- ``action_std_min``/``action_std_max``, ``wheel_saturation`` (share of wheel
  joints at >= 95 % of ``WHEEL_MAX_SPEED``), ``loss/<name>`` (incl. aux losses
  such as rnd/symmetry), ``learning_rate``, ``steps_per_s``

Every probe is best-effort: a missing field is written as null and never
stops training. ``health(rows)`` turns the last rows into flags (train/health.json).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

WHEEL_MAX_SPEED = 40.0          # rad/s, the robot's wheel velocity limit
G = 9.81

# health thresholds: (key, lo, hi, message)
HEALTH_BANDS = (
    ("tracking_share", 0.6, 0.8, "tracking reward share outside 60-80 %: penalties dominate or tracking is too easy"),
    ("explained_variance", 0.5, None, "critic explains < 50 % of the return variance"),
    ("clip_fraction", None, 0.3, "more than 30 % of samples clipped: lower the learning rate or desired_kl"),
    ("max_ratio", None, 3.0, "policy ratio above 3: unstable update"),
    ("action_std_min", 0.05, None, "an action std collapsed below 0.05: exploration is gone"),
    ("action_std_max", None, 2.0, "an action std above 2: the policy is mostly noise"),
    ("done_rate", None, 0.02, "more than 2 % of steps end an episode: robots fall/terminate early"),
    ("wheel_saturation", None, 0.3, "wheels at the velocity limit more than 30 % of the time"),
    ("grad_norm", None, 10.0, "large gradient norm (before clipping)"),
)


def _f(x) -> float | None:
    try:
        v = float(x.item() if hasattr(x, "item") else x)
    except Exception:  # noqa: BLE001
        return None
    return None if math.isnan(v) or math.isinf(v) else round(v, 6)


def _mean_extras(ep_extras: list[dict]) -> dict[str, float]:
    import torch
    acc: dict[str, list[float]] = {}
    for info in ep_extras:
        for k, v in info.items():
            if isinstance(v, torch.Tensor):
                v = v.float().mean().item() if v.numel() else None
            v = _f(v)
            if v is not None:
                acc.setdefault(k, []).append(v)
    return {k: sum(v) / len(v) for k, v in acc.items()}


def map_extras(means: dict[str, float]) -> dict[str, float]:
    """mjlab extras keys -> metric names (Episode_Reward/x -> reward/x, ...)."""
    out = {}
    for k, v in means.items():
        if k.startswith("Episode_Reward/"):
            out["reward/" + k.split("/", 1)[1]] = v
        elif k.startswith("Episode_Termination/"):
            out["termination/" + k.split("/", 1)[1]] = v
        elif k.startswith("Curriculum/"):
            out["curriculum/" + k.split("/", 1)[1]] = v
        elif k.startswith("Metrics/"):
            out["env_metric/" + k.split("/", 1)[1]] = v
        else:
            out["extra/" + k] = v
    return out


def tracking_share(row: dict) -> float | None:
    pos = {k: v for k, v in row.items() if k.startswith("reward/") and v is not None and v > 0}
    tot = sum(pos.values())
    if tot <= 0:
        return None
    return round(sum(v for k, v in pos.items() if k.split("/", 1)[1].startswith("track")) / tot, 4)


def storage_stats(storage: Any, gamma: float) -> dict:
    """Value-fit and rollout statistics from an rsl_rl RolloutStorage (before update clears it)."""
    import torch
    out: dict[str, Any] = {}
    try:
        v, ret, adv = storage.values.float(), storage.returns.float(), storage.advantages.float()
        var = torch.var(ret)
        out["explained_variance"] = _f(1.0 - torch.var(ret - v) / var) if var > 1e-12 else None
        out["rms_return_minus_value"] = _f(torch.sqrt(torch.mean((ret - v) ** 2)))
        a = adv.flatten()
        out["adv_std"] = _f(a.std())
        if a.numel() > 1:
            q = torch.quantile(a[: 1_000_000], torch.tensor([0.05, 0.95], device=a.device))
            out["adv_p05"], out["adv_p95"] = _f(q[0]), _f(q[1])
        r, d = storage.rewards.float(), storage.dones.float()
        out["done_rate"] = _f(d.mean())
        if v.shape[0] > 1:  # one-step TD error inside the rollout (last step has no next value)
            td = r[:-1] + gamma * v[1:] * (1.0 - d[:-1]) - v[:-1]
            out["td_error_rms"] = _f(torch.sqrt(torch.mean(td ** 2)))
    except Exception:  # noqa: BLE001, S110 - best-effort probe
        pass
    return out


def policy_stats(alg: Any, batch: Any) -> dict:
    """KL, clip fraction, max ratio and PPO-loss grad norm on one stored mini-batch,
    after the update (old = rollout policy). Gradients are zeroed afterwards."""
    import torch
    out: dict[str, Any] = {}
    try:
        actor = alg.actor
        actor(batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[0], stochastic_output=True)
        logp = actor.get_output_log_prob(batch.actions)
        ratio = torch.exp(logp - torch.squeeze(batch.old_actions_log_prob))
        clip = float(getattr(alg, "clip_param", 0.2))
        with torch.no_grad():
            params = tuple(p for p in actor.output_distribution_params)
            try:
                out["kl"] = _f(torch.mean(actor.get_kl_divergence(batch.old_distribution_params, params)))
            except Exception:  # noqa: BLE001
                out["kl"] = _f(torch.mean(torch.squeeze(batch.old_actions_log_prob) - logp))
            out["clip_fraction"] = _f(((ratio - 1.0).abs() > clip).float().mean())
            out["max_ratio"] = _f(ratio.max())
        adv = torch.squeeze(batch.advantages)
        loss = torch.max(-adv * ratio, -adv * torch.clamp(ratio, 1 - clip, 1 + clip)).mean()
        params_ = [p for p in actor.parameters() if p.requires_grad]
        grads = torch.autograd.grad(loss, params_, allow_unused=True)
        out["grad_norm"] = _f(torch.sqrt(sum((g.float() ** 2).sum() for g in grads if g is not None)))
    except Exception:  # noqa: BLE001, S110 - best-effort probe
        pass
    return out


def robot_snapshot(env: Any) -> dict:
    """Achieved forward speed, tilt, instantaneous CoT and wheel saturation (fleet means)."""
    import torch
    out: dict[str, Any] = {}
    try:
        base = getattr(env, "unwrapped", env)
        robot = base.scene["robot"]
        d = robot.data
        vx = d.root_link_lin_vel_b[:, 0]
        out["achieved/speed_mps"] = _f(vx.mean())
        g = d.projected_gravity_b
        tilt = torch.rad2deg(torch.acos(torch.clamp(-g[:, 2], -1.0, 1.0)))
        out["achieved/tilt_deg"] = _f(tilt.mean())
        names = list(getattr(robot, "joint_names", []) or [])
        qd = d.joint_vel
        tau = getattr(d, "actuator_force", None)
        if tau is None:
            tau = getattr(d, "applied_torque", None)
        mass = None
        try:
            mass = base.sim.model.body_mass[0].sum().item()
        except Exception:  # noqa: BLE001
            mass = None
        if tau is not None and mass and tau.shape == qd.shape:
            p = (tau * qd).abs().sum(-1)
            v = torch.linalg.norm(d.root_link_lin_vel_b[:, :2], dim=-1)
            moving = v > 0.2
            if moving.any():
                out["achieved/cot"] = _f((p[moving] / (mass * G * v[moving])).mean())
        wid = [i for i, n in enumerate(names) if "wheel" in n]
        if wid:
            out["wheel_saturation"] = _f((qd[:, wid].abs() >= 0.95 * WHEEL_MAX_SPEED).float().mean())
    except Exception:  # noqa: BLE001, S110 - best-effort probe
        pass
    return out


def instrument(runner: Any, log_dir: Path, exp: dict | None = None, on_row=None) -> Path:
    """Attach the metrics hooks to ``runner``; returns the metrics.jsonl path.
    ``on_row(row)``, if given, sees each iteration's metrics (saturation checks)."""
    import torch
    path = Path(log_dir) / "metrics.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    alg, logger = runner.alg, runner.logger
    gamma = float(getattr(alg, "gamma", 0.99))
    state: dict[str, Any] = {}
    orig_update, orig_log = alg.update, logger.log

    def update():
        pre = storage_stats(alg.storage, gamma)
        batch = None
        try:
            if not (alg.actor.is_recurrent or alg.critic.is_recurrent):
                n = alg.storage.num_transitions_per_env * alg.storage.num_envs
                batch = next(iter(alg.storage.mini_batch_generator(max(1, n // 8192), 1)))
        except Exception:  # noqa: BLE001
            batch = None
        loss = orig_update()
        post = policy_stats(alg, batch) if batch is not None else {}
        state.update(pre=pre, post=post, snap=robot_snapshot(runner.env))
        return loss

    def log(*args, **kw):
        it = kw.get("it", args[0] if args else None)
        row: dict[str, Any] = {"iteration": it, "time": round(time.time(), 2)}
        try:
            row.update(map_extras(_mean_extras(list(getattr(logger, "ep_extras", []) or []))))
        except Exception:  # noqa: BLE001, S110 - best-effort probe
            pass
        row["tracking_share"] = tracking_share(row)
        for k, v in (kw.get("loss_dict") or {}).items():
            row[f"loss/{k}"] = _f(v)
        row["learning_rate"] = _f(kw.get("learning_rate"))
        std = kw.get("action_std")
        if isinstance(std, torch.Tensor) and std.numel():
            row["action_std_min"], row["action_std_max"] = _f(std.min()), _f(std.max())
        ct, lt = kw.get("collect_time"), kw.get("learn_time")
        try:
            steps = int(runner.cfg["num_steps_per_env"]) * int(runner.env.num_envs)
            row["steps_per_s"] = _f(steps / max(1e-9, float(ct) + float(lt)))
            row["collect_s"], row["learn_s"] = _f(ct), _f(lt)
        except Exception:  # noqa: BLE001, S110 - best-effort probe
            pass
        for part in ("pre", "post", "snap"):
            row.update(state.pop(part, {}) or {})
        try:
            lb = getattr(logger, "lenbuffer", None)
            if lb:
                row["ep_len_mean"] = _f(sum(lb) / len(lb))
        except Exception:  # noqa: BLE001, S110 - best-effort probe
            pass
        stop = iteration_guard(runner, row)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        if on_row:
            try:
                on_row(row)
            except Exception as e:  # noqa: BLE001 - a side check must never stop training
                print(f"[xfarm][warn] saturation check failed: {e}", flush=True)
        res = orig_log(*args, **kw)
        if stop:
            from .nan_guard import NanGuardStop
            raise NanGuardStop(stop)
        return res

    alg.update, logger.log = update, log
    return path


def iteration_guard(runner: Any, row: dict) -> str | None:
    """Once per iteration: NaN-guard counts into ``row``, a snapshot of the last good weights
    (``runner._xfarm_good`` = (iterations, state)), and the stop reason when the guard says so."""
    from .nan_guard import params_finite, snapshot
    runner._xfarm_iters = int(getattr(runner, "_xfarm_iters", 0)) + 1
    env = getattr(runner, "env", None)
    stop, frac = None, 0.0
    take = getattr(env, "take_counts", None)
    if callable(take):
        try:
            c = take()
            row.update(c)
            frac = float(c.get("nan_env_frac") or 0.0)
            stop = env.stop_check(frac)
        except Exception as e:  # noqa: BLE001 - the guard never stops training by itself crashing
            print(f"[xfarm][warn] nan_guard accounting failed: {e}")
    try:
        finite = params_finite(runner)
        row["params_finite"] = finite
        mx = float(getattr(env, "_g_cfg", {}).get("nan_guard_max_frac", 0.05)) if callable(take) else 1.0
        if finite and frac <= mx and not stop:
            runner._xfarm_good = (runner._xfarm_iters, snapshot(runner))
        elif not finite and not stop:
            stop = "unstable: policy weights became non-finite (NaN/Inf)"
    except Exception:  # noqa: BLE001, S110 - best-effort
        pass
    if stop:
        row["stop_reason"] = stop
    return stop


def read_rows(path: Path) -> list[dict]:
    p = Path(path)
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def health(rows: list[dict], last: int = 20) -> dict:
    """Means of the last ``last`` iterations and the flags from ``HEALTH_BANDS``."""
    tail = rows[-last:]
    keys = sorted({k for r in tail for k, v in r.items() if isinstance(v, (int, float)) and k not in ("time",)})
    means = {}
    for k in keys:
        vals = [r[k] for r in tail if isinstance(r.get(k), (int, float))]
        if vals:
            means[k] = round(sum(vals) / len(vals), 6)
    flags = []
    for k, lo, hi, msg in HEALTH_BANDS:
        v = means.get(k)
        if v is None:
            continue
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            flags.append({"metric": k, "value": v, "band": [lo, hi], "message": msg})
    flags += nan_flags(rows) + instability_flags(rows)
    return {"iterations": len(rows), "window": len(tail), "means": means, "flags": flags,
            "ok": not flags, "missing": [k for k, *_ in HEALTH_BANDS if k not in means]}


STABILITY_HINT = ("lower algo.learning_rate (or desired_kl), check the reward terms (weights/signs) and "
                  "observation scales")


def nan_flags(rows: list[dict]) -> list[dict]:
    """NaN-guard events anywhere in the run, and a guard stop."""
    bad = [r for r in rows if (r.get("nan_envs") or 0) > 0]
    out = []
    if bad:
        worst = max(float(r.get("nan_env_frac") or 0) for r in bad)
        out.append({"metric": "nan_envs", "value": sum(int(r["nan_envs"]) for r in bad), "band": [None, 0],
                    "message": f"non-finite obs/reward/actions in {len(bad)} iteration(s) (first at iteration "
                               f"{bad[0].get('iteration')}, worst {100 * worst:.2f} % of env-steps); "
                               f"envs were sanitised and reset. {STABILITY_HINT}"})
    stop = next((r["stop_reason"] for r in rows if r.get("stop_reason")), None)
    if stop:
        out.append({"metric": "stop_reason", "value": stop, "band": [None, None],
                    "message": f"training stopped early ({stop}); the last good policy was exported. {STABILITY_HINT}"})
    if any(r.get("params_finite") is False for r in rows):
        out.append({"metric": "params_finite", "value": False, "band": [None, None],
                    "message": f"policy weights became non-finite; an earlier finite policy was exported. {STABILITY_HINT}"})
    return out


def _roll(vals: list[float], w: int) -> list[float]:
    return [sum(vals[i - w:i]) / w for i in range(w, len(vals) + 1)]


def instability_flags(rows: list[dict], w: int = 5) -> list[dict]:
    """Early instability: mean episode length collapsing (< 50 % of its peak) or falls
    spiking (>= 2x their low), comparing the last ``w`` iterations with the earlier run."""
    out = []
    if len(rows) < 2 * w:
        return out

    ln = [float(r["ep_len_mean"]) for r in rows if isinstance(r.get("ep_len_mean"), (int, float))]
    if len(ln) >= 2 * w:
        peak, last = max(_roll(ln[:-w], w)), sum(ln[-w:]) / w
        if peak > 0 and last < 0.5 * peak:
            out.append({"metric": "ep_len_mean", "value": round(last, 3), "band": [round(0.5 * peak, 3), None],
                        "message": f"episode length collapsed from {peak:.1f} to {last:.1f} steps: the policy "
                                   f"is getting worse (early instability). {STABILITY_HINT}"})
    fk = sorted({k for r in rows for k in r if k.startswith("termination/") and ("fell" in k or "fall" in k)})
    for k in fk:
        fv = [float(r[k]) for r in rows if isinstance(r.get(k), (int, float))]
        if len(fv) < 2 * w:
            continue
        low, last = min(_roll(fv[:-w], w)), sum(fv[-w:]) / w
        if (low > 0 and last >= 2 * low) or (low == 0 and last >= 1):
            out.append({"metric": k, "value": round(last, 3), "band": [None, round(2 * low, 3)],
                        "message": f"{k.split('/', 1)[1]} spiked from {low:.2f} to {last:.2f}: robots fall far more "
                                   f"than earlier in training (early instability). {STABILITY_HINT}"})
    return out


def write_health(log_dir: Path) -> dict:
    h = health(read_rows(Path(log_dir) / "metrics.jsonl"))
    (Path(log_dir) / "health.json").write_text(json.dumps(h, indent=2), encoding="utf-8")
    return h
