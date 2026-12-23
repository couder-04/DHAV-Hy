"""``xfarm export <run|policy dir|policy.pt> --out DIR``: a submission folder for the robot.

Writes:

* ``final.pt``           TorchScript actor (one network, obs -> 16 actions), CPU: the
                         submitted policy (the repo must always hold the latest one)
* ``policy.pt``          byte-identical alias of ``final.pt`` (envsuite / older tools)
* ``policy.onnx``        copied when the run has one
* ``deploy.yaml``        the training deploy spec, plus ``commands`` (vx/vy/yaw max) and
                         ``history_init`` (standing | current | zeros) with
                         ``history_backfill_first_frame`` for envsuite < 1.2.1
* ``architecture.json``  layers, activation, normaliser, obs/action layout
* ``actor_weights.npz``  the same weights as plain arrays
* ``architecture.py``    a torch ``nn.Module`` that rebuilds the actor from the npz
* ``runner.py``          numpy-only 50 Hz runner (obs history + action -> joint targets)
* ``model.card``         auto-filled from ``xfarm/templates/model.card``
* ``SHA256SUMS``

The numpy forward in ``runner.py`` is checked against the TorchScript forward
on random inputs before anything is written as "verified".
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import shutil
import string
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from . import __version__
from .checks import format_checks, locate, run_checks

ACTIVATIONS = {"ELU": "elu", "ReLU": "relu", "Tanh": "tanh", "LeakyReLU": "leaky_relu", "SiLU": "silu",
               "Sigmoid": "sigmoid", "Softsign": "softsign", "Identity": "identity", "Mish": "mish"}
# observation term -> width for the DHAV-Hy actor (wheel joint positions are zeroed, not dropped)
TERM_DIMS = {"generated_commands": 3, "builtin_sensor": 3, "projected_gravity": 3,
             "joint_pos_rel_without_wheel": 16, "joint_pos_rel": 16, "joint_vel_rel": 16,
             "last_action": 16, "base_ang_vel": 3, "base_lin_vel": 3}


# ----------------------------------------------------------------------------- network
def describe(module) -> dict:
    """Layers, activation and observation normaliser of an exported rsl_rl MLP actor."""
    sd = {k: v.detach().cpu().numpy() for k, v in module.state_dict().items()}
    kinds = {n: getattr(m, "original_name", type(m).__name__) for n, m in module.named_modules()}
    lin = [n for n, k in kinds.items() if k == "Linear"]
    acts = sorted({ACTIVATIONS.get(k, k) for k in kinds.values()
                   if k in ACTIVATIONS and k != "Identity"})
    unknown = sorted({k for n, k in kinds.items() if n and k not in ACTIVATIONS and k not in (
        "Linear", "MLP", "Sequential", "EmpiricalNormalization", "_IdentityDeterministicOutput",
        "_TorchMLPModel", "TorchMLPModel")})
    layers = [{"name": n, "in": int(sd[f"{n}.weight"].shape[1]), "out": int(sd[f"{n}.weight"].shape[0])}
              for n in lin]
    norm = {"type": "identity"}
    mean = next((k for k in sd if k.endswith(("_mean", ".mean"))), None)
    std = next((k for k in sd if k.endswith(("_std", ".std"))), None)
    if mean and std and "normalizer" in mean:
        eps = 1e-2
        try:
            eps = float(module.obs_normalizer.eps)
        except Exception:  # noqa: BLE001 - attribute not scripted
            pass
        norm = {"type": "empirical", "mean_key": mean, "std_key": std, "eps": eps,
                "formula": "(x - mean) / (std + eps)"}
    return {"layers": layers, "activation": acts[0] if len(acts) == 1 else (acts or ["identity"]),
            "normalizer": norm, "unknown_modules": unknown,
            "params": int(sum(v.size for v in sd.values())), "_sd": sd}


def _act(name: str, x):
    import numpy as np
    if name == "elu":
        return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
    if name == "relu":
        return np.maximum(x, 0)
    if name == "tanh":
        return np.tanh(x)
    if name == "leaky_relu":
        return np.where(x > 0, x, 0.01 * x)
    if name == "silu":
        return x / (1 + np.exp(-x))
    if name == "sigmoid":
        return 1 / (1 + np.exp(-x))
    if name == "softsign":
        return x / (1 + np.abs(x))
    if name == "mish":
        return x * np.tanh(np.log1p(np.exp(x)))
    return x


def numpy_forward(arch: dict, w: dict, x):
    import numpy as np
    x = np.asarray(x, dtype=np.float32)
    n = arch["normalizer"]
    if n["type"] == "empirical":
        x = (x - w["obs_mean"]) / (w["obs_std"] + n["eps"])
    k = len(arch["layers"])
    for i in range(k):
        x = x @ w[f"W{i}"].T + w[f"b{i}"]
        if i < k - 1:
            x = _act(arch["activation"], x)
    return x


# ----------------------------------------------------------------------------- deploy.yaml
def _speed_params(run: Path | None, exp: dict | None) -> dict:
    """speed_levels params actually used in training (env.yaml dump), else the experiment's."""
    if run is not None:
        envy = run / "train" / "params" / "env.yaml"
        if envy.is_file():
            try:
                env = yaml.safe_load(envy.read_text(encoding="utf-8")) or {}
                p = ((env.get("curriculum") or {}).get("speed_levels") or {}).get("params") or {}
                if p:
                    return p
            except yaml.YAMLError:
                pass
    sp = dict(((exp or {}).get("curriculum") or {}).get("speed") or {})
    from .rewards_map import s6_speed_fixes
    s6 = s6_speed_fixes(exp)
    if s6 is not None:
        sp["x_max"] = s6["x_max"]
    return sp


def command_limits(run: Path | None, exp: dict | None, deploy: dict) -> tuple[dict, str]:
    """vx/vy/yaw max for RC stick = 1.0: deploy.yaml commands > speed curriculum > suite default."""
    try:
        from envsuite.suites import DEFAULT_VX_MAX, DEFAULT_VY_MAX, DEFAULT_WZ_MAX
    except Exception:  # noqa: BLE001
        DEFAULT_VX_MAX, DEFAULT_VY_MAX, DEFAULT_WZ_MAX = 5.0, 0.5, 1.0
    have = deploy.get("commands") if isinstance(deploy.get("commands"), dict) else {}
    if all(have.get(k) for k in ("vx_max", "vy_max", "wz_max")):
        return {k: float(have[k]) for k in ("vx_max", "vy_max", "wz_max")}, "deploy.yaml"
    sp = _speed_params(run, exp)
    out = {"vx_max": sp.get("x_max"), "vy_max": sp.get("y_cap"), "wz_max": sp.get("yaw_cap")}
    src = "speed curriculum" if any(v is not None for v in out.values()) else "suite default"
    for k, d in (("vx_max", DEFAULT_VX_MAX), ("vy_max", DEFAULT_VY_MAX), ("wz_max", DEFAULT_WZ_MAX)):
        v = have.get(k) if have.get(k) is not None else out[k]
        out[k] = abs(float(v)) if v is not None else float(d)
    return out, src


def finalize_deploy(deploy: dict, run: Path | None, exp: dict | None) -> tuple[dict, str]:
    d = dict(deploy)
    lim, src = command_limits(run, exp, d)
    d["commands"] = {**(d.get("commands") if isinstance(d.get("commands"), dict) else {}), **lim}
    from .experiment import history_init_mode
    hi = history_init_mode(exp)
    d["history_init"] = hi
    # envsuite < 1.2.1 only reads the backfill flag: standing falls back to "current" there
    d["history_backfill_first_frame"] = hi in ("current", "standing")
    d.setdefault("policy_dt", 0.02)
    return d, src


HISTORY_INIT_LABELS = {"standing": "standing (H-1 standing frames, then the first frame)",
                       "current": "current (first frame repeated)", "zeros": "zeros (H-1 zero frames)"}


def _history_init_label(dep: dict) -> str:
    hi = dep.get("history_init") or ("current" if dep.get("history_backfill_first_frame", True) else "zeros")
    return HISTORY_INIT_LABELS.get(hi, str(hi))


# ----------------------------------------------------------------------------- run metadata
def _read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _run_meta(run: Path | None) -> dict:
    if run is None:
        return {}
    meta = {"job": _read_json(run / "job_result.json"), "results": _read_json(run / "eval" / "results.json")}
    cfg = run / "experiment" / "config.yaml"
    if cfg.is_file():
        try:
            from .experiment import parse
            meta["exp"] = parse({"config.yaml": cfg.read_text(encoding="utf-8")})
        except Exception:  # noqa: BLE001
            meta["exp"] = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
    return meta


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _eval_block(res: dict) -> str:
    if not res:
        return "Not evaluated yet: `xfarm eval <run>`."
    a = res.get("aggregate") or {}
    rows = ["| Scenario | Score | Falls | Note |", "|---|---|---|---|"]
    for name, s in sorted((res.get("scenarios") or {}).items()):
        note = ""
        d = s.get("dash") or {}
        if d:
            note = (f"100 m in {d['time_to_distance_s']} s" if d.get("crossed")
                    else f"reached {d.get('progress_m')} m")
        sa = s.get("aggregate", s)
        rows.append(f"| {name} | {sa.get('score', s.get('score'))} | {sa.get('falls', s.get('falls'))} | {note} |")
    return f"Overall score **{a.get('score')}**, falls {a.get('falls')}.\n\n" + "\n".join(rows)


# ----------------------------------------------------------------------------- main
def export(src: Path, out: Path, cfg=None, name: str | None = None, checkpoint: Path | None = None,
           deploy: Path | None = None, contact: str = "<team>", force: bool = False) -> dict:
    import numpy as np
    import torch

    src = Path(src)
    loc = locate(src)
    if deploy:
        loc["deploy"] = Path(deploy)
    if checkpoint:
        loc["checkpoint"] = Path(checkpoint)
    if loc["policy"] is None:
        raise FileNotFoundError(f"no final.pt / policy.pt under {src}")
    out = Path(out)
    if out.exists() and any(out.iterdir()) and not force:
        raise FileExistsError(f"{out} is not empty (use --force)")
    out.mkdir(parents=True, exist_ok=True)
    meta = _run_meta(loc["run"])
    exp = meta.get("exp")

    import warnings
    warnings.filterwarnings("ignore", message=".*torch.jit.*deprecated", category=FutureWarning)
    module = torch.jit.load(str(loc["policy"]), map_location="cpu").eval()
    info = describe(module)
    sd = info.pop("_sd")
    if info["unknown_modules"]:
        print(f"[xfarm][warn] modules the numpy runner does not know: {info['unknown_modules']}")
    if isinstance(info["activation"], list):
        raise ValueError(f"mixed activations {info['activation']}: the numpy runner needs one")

    dep_raw = yaml.safe_load(loc["deploy"].read_text(encoding="utf-8")) if loc["deploy"] else {}
    if not dep_raw:
        print("[xfarm][warn] no deploy.yaml found; writing a minimal one (pass --deploy)")
    dep, cmd_src = finalize_deploy(dep_raw or {}, loc["run"], exp)
    obs_dim = info["layers"][0]["in"]
    act_dim = info["layers"][-1]["out"]

    # weights
    w: dict[str, Any] = {}
    for i, layer in enumerate(info["layers"]):
        w[f"W{i}"] = sd[f"{layer['name']}.weight"].astype(np.float32)
        w[f"b{i}"] = sd[f"{layer['name']}.bias"].astype(np.float32)
    if info["normalizer"]["type"] == "empirical":
        w["obs_mean"] = sd[info["normalizer"]["mean_key"]].reshape(-1).astype(np.float32)
        w["obs_std"] = sd[info["normalizer"]["std_key"]].reshape(-1).astype(np.float32)

    # verify numpy == TorchScript
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, obs_dim)).astype(np.float32)
    with torch.no_grad():
        ref = module(torch.from_numpy(x)).numpy()
    err = float(np.max(np.abs(numpy_forward(info, w, x) - ref)))
    verified = err < 1e-4

    arch = {"format": "xfarm-actor/1", "networks": 1, "obs_dim": obs_dim, "act_dim": act_dim,
            "layers": [{"in": la["in"], "out": la["out"]} for la in info["layers"]],
            "activation": info["activation"], "normalizer": {k: v for k, v in info["normalizer"].items()
                                                              if not k.endswith("_key")},
            "params": info["params"], "recurrent": False,
            "numpy_matches_torchscript": verified, "numpy_max_abs_err": err,
            "policy_dt": dep.get("policy_dt"), "history_size": dep.get("history_size"),
            "num_one_step_obs": dep.get("num_one_step_obs"),
            "history_layout": dep.get("history_layout", "term_major_oldest_first"),
            "history_init": dep.get("history_init"),
            "history_backfill_first_frame": dep.get("history_backfill_first_frame")}

    shutil.copy2(loc["policy"], out / "final.pt")
    shutil.copy2(out / "final.pt", out / "policy.pt")  # alias (a copy: symlinks break on some checkouts)
    onnx = loc["policy"].with_suffix(".onnx")
    if onnx.is_file():
        shutil.copy2(onnx, out / "policy.onnx")
    (out / "deploy.yaml").write_text(yaml.safe_dump(dep, sort_keys=False), encoding="utf-8")
    (out / "architecture.json").write_text(json.dumps(arch, indent=2) + "\n", encoding="utf-8")
    np.savez(out / "actor_weights.npz", **w)
    for f in ("architecture.py", "runner.py"):
        (out / f).write_text(resources.files("xfarm.templates").joinpath(f"export_{f}").read_text(encoding="utf-8"),
                             encoding="utf-8")

    chk = run_checks(out, cfg, deploy=out / "deploy.yaml", checkpoint=loc["checkpoint"])
    card = _card(out, name or (exp or {}).get("name") or src.stem, meta, arch, dep, cmd_src, chk, contact)
    (out / "model.card").write_text(card, encoding="utf-8")
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text("".join(f"{_sha(p)}  {p.name}\n" for p in files), encoding="utf-8")
    if not verified:
        print(f"[xfarm][warn] numpy runner differs from TorchScript by {err:.2e}; use policy.pt")
    return {"out": str(out), "files": [p.name for p in files] + ["SHA256SUMS"], "verified": verified,
            "max_abs_err": err, "checks": chk, "commands": dep["commands"], "command_source": cmd_src}


def _fmt(v, pattern: str) -> str:
    return "task default" if v is None else pattern.format(v)


def _card(out: Path, name: str, meta: dict, arch: dict, dep: dict, cmd_src: str, chk: dict,
          contact: str) -> str:
    job, res, exp = meta.get("job") or {}, meta.get("results") or {}, meta.get("exp") or {}
    tr = job.get("train") or {}
    cur = exp.get("curriculum") or {}
    sf = cur.get("speed_first") or {}
    sp = cur.get("speed") or {}
    curriculum = (f"speed {sp.get('x_min', '?')} -> {sp.get('x_max', '?')} m/s"
                  + (f", speed-first (terrain after vx {sf.get('terrain_after_vx')} m/s)" if sf.get("enabled") else "")
                  + (", terrain levels" if cur.get("terrain", True) else ", no terrain curriculum")) if exp else "n/a"
    try:
        import envsuite
        ev_v, suite_v = envsuite.__version__, envsuite.SUITE_VERSION
    except Exception:  # noqa: BLE001
        ev_v, suite_v = "n/a", "n/a"
    files = "\n".join(f"- `{p.name}`" for p in sorted(out.iterdir()) if p.is_file()) + "\n- `model.card`\n- `SHA256SUMS`"
    layers = " -> ".join([str(arch["obs_dim"])] + [str(la["out"]) for la in arch["layers"]])
    lat = next((c for c in chk["checks"] if c["name"] == "latency"), {})
    notes = [(f"numpy runner {'matches' if arch['numpy_matches_torchscript'] else 'DIFFERS FROM'} "
              f"TorchScript (max abs err {arch['numpy_max_abs_err']:.1e}).")]
    if lat.get("p99_ms") is not None:
        notes.append(f"Latency p99 {lat['p99_ms']} ms on one laptop CPU thread against a "
                     f"{lat.get('laptop_budget_ms')} ms budget (assumes the Raspberry Pi 4B is about 4x slower "
                     f"than the laptop, for its {lat.get('target_budget_ms')} ms tick).")
    vals = {
        "name": name, "sha256": _sha(out / "final.pt"), "date": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "xfarm_version": __version__, "experiment": exp.get("name", name), "commit": job.get("commit") or "n/a",
        "contact": contact, "networks": "1 (feed-forward, no recurrent state)", "architecture": f"MLP {layers}",
        "activation": arch["activation"], "normalizer": arch["normalizer"]["type"],
        "params": f"{arch['params']:,}", "obs_dim": arch["obs_dim"],
        "one_step_obs": dep.get("num_one_step_obs", "?"), "history_size": dep.get("history_size", "?"),
        "history_layout": dep.get("history_layout", "term_major_oldest_first"),
        "history_init": _history_init_label(dep),
        "act_dim": arch["act_dim"], "policy_dt": dep.get("policy_dt"),
        "policy_hz": round(1 / float(dep["policy_dt"]), 2) if dep.get("policy_dt") else "?",
        "vx_max": dep["commands"]["vx_max"], "vy_max": dep["commands"]["vy_max"],
        "wz_max": dep["commands"]["wz_max"], "cmd_source": cmd_src,
        "checks": "```\n" + format_checks(chk) + "\n```", "iterations": tr.get("iterations", "n/a"),
        "num_envs": tr.get("num_envs", "n/a"), "device": tr.get("device", "n/a"),
        "train_seconds": tr.get("train_seconds", "n/a"),
        "max_slope": _fmt((exp.get("terrain") or {}).get("max_slope_deg"), "{} deg"),
        "com_offset": _fmt((exp.get("domain_rand") or {}).get("com_offset_m"), "+/- {} m"),
        "curriculum": curriculum, "envsuite_version": res.get("envsuite_version", ev_v),
        "suite_version": res.get("suite_version", suite_v), "eval": _eval_block(res), "files": files,
        "notes": "\n".join(f"- {n}" for n in notes),
    }
    tpl = resources.files("xfarm.templates").joinpath("model.card").read_text(encoding="utf-8")
    return string.Template(tpl).safe_substitute(vals)
