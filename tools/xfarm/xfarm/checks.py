"""Deployability checks for an exported policy (``xfarm check``, run by ``xfarm smoke``).

The organiser's rules for the robot:

* one network that maps the observation to all 16 actions (12 leg joint
  position targets + 4 wheel velocity targets), with no second network or
  recurrent state;
* the policy runs at 50 Hz (``deploy.yaml`` ``policy_dt: 0.02``);
* inference has to fit the 20 ms tick on the onboard Raspberry Pi 4B.

Latency is measured here on one CPU thread at batch 1. We cannot time a Pi
from a laptop, so the default budget assumes the Pi 4B is about 4x slower
than one laptop core: <= 5 ms on the laptop (``checks.laptop_budget_ms``).
A high PPO action std (``checks.max_action_std``) means the policy is still
exploring; the deterministic export ignores the std, so it is only a warning.

Each check is ``{"name", "status": ok|warn|fail|skip, "detail", ...}``.
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

DEFAULTS = {"act_dim": 16, "policy_hz": 50.0, "target_budget_ms": 20.0, "laptop_budget_ms": 5.0,
            "max_action_std": 0.5, "latency_iters": 300}
RECURRENT = ("LSTM", "GRU", "RNN", "Memory")


def _settings(cfg=None, **over) -> dict:
    s = dict(DEFAULTS)
    if cfg is not None:
        s.update({k: v for k, v in (cfg.get("checks") or {}).items() if v is not None})
    s.update({k: v for k, v in over.items() if v is not None})
    return s


def _check(name: str, status: str, detail: str, **extra) -> dict:
    return {"name": name, "status": status, "detail": detail, **extra}


POLICY_FILES = ("final.pt", "policy.pt")  # final.pt = the submitted policy; policy.pt = alias


def locate(path: Path) -> dict[str, Path | None]:
    """Find policy.pt, deploy.yaml and the newest training checkpoint from a run dir,
    a policy dir or a policy file."""
    path = Path(path)
    run = None
    if path.is_file():
        pol = path
        pdir = path.parent
    else:
        pdir = path / "policy" if any((path / "policy" / f).is_file() for f in POLICY_FILES) else path
        pol = next((pdir / f for f in POLICY_FILES if (pdir / f).is_file()), None)
    if pdir.name == "policy":
        run = pdir.parent
    elif path.is_dir() and (path / "train").is_dir():
        run = path
    deploy = next((p for p in (pdir / "deploy.yaml", pdir / "params" / "deploy.yaml") if p.is_file()), None)
    if deploy is None and run is not None and (run / "train" / "params" / "deploy.yaml").is_file():
        deploy = run / "train" / "params" / "deploy.yaml"
    ckpt = None
    for d in [x for x in (run / "train" if run else None, pdir) if x is not None and x.is_dir()]:
        cands = sorted(d.glob("model_*.pt"), key=lambda p: (int(p.stem.split("_")[-1])
                                                             if p.stem.split("_")[-1].isdigit() else -1))
        if cands:
            ckpt = cands[-1]
            break
    return {"policy": pol, "deploy": deploy, "checkpoint": ckpt, "run": run}


def action_std(ckpt: Path) -> dict | None:
    """Mean / max PPO action std from an rsl_rl checkpoint (std_param or log_std_param)."""
    import torch
    sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    actor = sd.get("actor_state_dict") or sd.get("model_state_dict") or {}
    for k, v in actor.items():
        leaf = k.split(".")[-1]
        if leaf in ("std_param", "std"):
            s = v.detach().float().abs()
            break
        if leaf in ("log_std_param", "log_std"):
            s = v.detach().float().exp()
            break
    else:
        return None
    return {"mean": round(float(s.mean()), 4), "max": round(float(s.max()), 4), "key": k}


def _deploy(path: Path | None) -> dict:
    if path is None:
        return {}
    import yaml
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def run_checks(path: Path, cfg=None, deploy: Path | None = None, checkpoint: Path | None = None,
               **over) -> dict:
    """All checks for a run dir / policy dir / policy.pt. Never raises for a bad policy."""
    import warnings
    warnings.filterwarnings("ignore", message=".*torch.jit.*deprecated", category=FutureWarning)
    s = _settings(cfg, **over)
    loc = locate(Path(path))
    if deploy:
        loc["deploy"] = Path(deploy)
    if checkpoint:
        loc["checkpoint"] = Path(checkpoint)
    out: dict[str, Any] = {"policy": str(loc["policy"]) if loc["policy"] else None,
                           "deploy_yaml": str(loc["deploy"]) if loc["deploy"] else None,
                           "checkpoint": str(loc["checkpoint"]) if loc["checkpoint"] else None,
                           "settings": s, "checks": []}
    add = out["checks"].append
    dep = _deploy(loc["deploy"])

    obs_dim = None
    try:
        from envsuite import contract as ct
        obs_dim, act_dim = int(ct.OBS_DIM), int(ct.ACT_DIM)
    except Exception:  # noqa: BLE001 - envsuite optional here
        act_dim = int(s["act_dim"])
    if dep.get("num_one_step_obs") and dep.get("history_size"):
        obs_dim = int(dep["num_one_step_obs"]) * int(dep["history_size"])

    # ---- rate
    dt = dep.get("policy_dt")
    want_dt = 1.0 / float(s["policy_hz"])
    if dt is None:
        add(_check("policy_rate", "warn", "no deploy.yaml policy_dt; the suite assumes 0.02 s (50 Hz)"))
    elif abs(float(dt) - want_dt) > 1e-6:
        add(_check("policy_rate", "fail", f"policy_dt {dt} s = {1 / float(dt):.1f} Hz, the robot runs "
                   f"{s['policy_hz']:g} Hz", policy_dt=float(dt)))
    else:
        add(_check("policy_rate", "ok", f"{s['policy_hz']:g} Hz (policy_dt {dt})", policy_dt=float(dt)))

    # ---- network
    if loc["policy"] is None:
        add(_check("network", "fail", f"no policy.pt under {path}"))
        out["status"] = summarize(out["checks"])
        return out
    try:
        import torch
    except ImportError:
        add(_check("network", "skip", "torch not installed"))
        out["status"] = summarize(out["checks"])
        return out
    try:
        m = torch.jit.load(str(loc["policy"]), map_location="cpu").eval()
    except Exception as e:  # noqa: BLE001
        add(_check("network", "fail", f"not a TorchScript module: {type(e).__name__}: {e}"))
        out["status"] = summarize(out["checks"])
        return out
    kinds = [getattr(mod, "original_name", type(mod).__name__) for _, mod in m.named_modules()]
    rec = sorted({k for k in kinds if any(r in k for r in RECURRENT)})
    weights = [(k, tuple(v.shape)) for k, v in m.state_dict().items() if k.endswith("weight") and v.dim() == 2]
    in_dim = weights[0][1][1] if weights else obs_dim
    if obs_dim is None:
        obs_dim = in_dim
    nparams = sum(int(v.numel()) for v in m.state_dict().values())
    info = {"obs_dim": obs_dim, "linear_layers": len(weights), "params": nparams,
            "layers": [w[1] for w in weights]}
    try:
        with torch.no_grad():
            x = torch.zeros(1, int(obs_dim))
            y = m(x)
            if isinstance(y, (tuple, list)):
                raise ValueError(f"forward returns {len(y)} tensors; the robot expects one action tensor")
            yr = m(torch.randn(8, int(obs_dim)))
        ok_shape = tuple(y.shape) == (1, act_dim) and tuple(yr.shape) == (8, act_dim)
        finite = bool(torch.isfinite(y).all() and torch.isfinite(yr).all())
        info.update(out_shape=list(y.shape))
        if rec:
            add(_check("network", "fail", f"recurrent modules {rec}: the robot runs one feed-forward network", **info))
        elif not ok_shape:
            add(_check("network", "fail", f"output {tuple(y.shape)}, need (1, {act_dim}) from one network", **info))
        elif not finite:
            add(_check("network", "fail", "non-finite actions", **info))
        else:
            add(_check("network", "ok", f"one network {obs_dim} -> {act_dim} "
                       f"({len(weights)} linear layers, {nparams:,} params)", **info))
    except Exception as e:  # noqa: BLE001
        add(_check("network", "fail", f"forward on (1, {obs_dim}) failed: {type(e).__name__}: {e}", **info))
        out["status"] = summarize(out["checks"])
        return out

    # ---- latency (one CPU thread, batch 1)
    n = int(s["latency_iters"])
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        x = torch.zeros(1, int(obs_dim))
        with torch.no_grad():
            for _ in range(30):
                m(x)
            ts = []
            for _ in range(n):
                t0 = time.perf_counter()
                m(x)
                ts.append((time.perf_counter() - t0) * 1e3)
    finally:
        torch.set_num_threads(prev)
    ts.sort()
    p50, p99 = statistics.median(ts), ts[min(len(ts) - 1, int(0.99 * len(ts)))]
    lat = {"p50_ms": round(p50, 4), "p99_ms": round(p99, 4), "iters": n,
           "laptop_budget_ms": s["laptop_budget_ms"], "target_budget_ms": s["target_budget_ms"]}
    if p99 <= float(s["laptop_budget_ms"]):
        add(_check("latency", "ok", f"p50 {p50:.3f} ms, p99 {p99:.3f} ms on 1 CPU thread "
                   f"(budget {s['laptop_budget_ms']:g} ms here ~ {s['target_budget_ms']:g} ms on the RPi 4B)", **lat))
    else:
        add(_check("latency", "warn", f"p99 {p99:.3f} ms > {s['laptop_budget_ms']:g} ms laptop budget "
                   f"(proxy for the {s['target_budget_ms']:g} ms RPi 4B tick): shrink the network", **lat))

    # ---- action std
    if loc["checkpoint"] is None:
        add(_check("action_std", "skip", "no model_*.pt checkpoint next to the policy"))
    else:
        try:
            st = action_std(loc["checkpoint"])
        except Exception as e:  # noqa: BLE001
            st = None
            add(_check("action_std", "skip", f"cannot read {loc['checkpoint'].name}: {e}"))
        if st is not None:
            lim = float(s["max_action_std"])
            if st["mean"] > lim:
                add(_check("action_std", "warn", f"mean action std {st['mean']} (max {st['max']}) > {lim}: "
                           "still exploring; train longer or lower init_std / entropy_coef", **st))
            else:
                add(_check("action_std", "ok", f"mean action std {st['mean']} (max {st['max']})", **st))
        elif not any(c["name"] == "action_std" for c in out["checks"]):
            add(_check("action_std", "skip", "no std parameter in the checkpoint"))
    out["status"] = summarize(out["checks"])
    return out


def summarize(checks: list[dict]) -> str:
    st = {c["status"] for c in checks}
    return "fail" if "fail" in st else ("warn" if "warn" in st else "ok")


def format_checks(res: dict) -> str:
    mark = {"ok": "ok  ", "warn": "warn", "fail": "FAIL", "skip": "skip"}
    lines = [f"[{mark[c['status']]}] {c['name']:<12} {c['detail']}" for c in res["checks"]]
    return "\n".join(lines)
