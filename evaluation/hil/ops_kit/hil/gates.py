"""Startup gates: policy + deploy hashes and organiser deploy checks."""
from __future__ import annotations

import hashlib
from pathlib import Path


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def policy_paths(policy: Path | str) -> tuple[Path, Path]:
    p = Path(policy).expanduser().resolve()
    y = p.with_name("deploy.yaml")
    if not y.is_file():
        raise FileNotFoundError(f"deploy.yaml must sit next to the policy: missing {y}")
    return p, y


def hashes(policy: Path | str) -> dict:
    pt, yml = policy_paths(policy)
    return {"final_pt": file_sha256(pt), "deploy_yaml": file_sha256(yml),
            "final_pt_path": str(pt), "deploy_yaml_path": str(yml)}


def check_deploy(cfg: dict, *, require_obs: int = 60, max_wheel_kd: float = 1.5,
                 require_hz: float = 50.0) -> list[str]:
    """Hard failures (refuse to start)."""
    err: list[str] = []
    obs = int(cfg.get("num_one_step_obs", -1))
    if obs != require_obs:
        err.append(f"num_one_step_obs={obs} (need {require_obs})")
    dt = float(cfg.get("control_dt") or cfg.get("policy_dt") or (1.0 / require_hz))
    if cfg.get("control_dt") is None and "decimation" in cfg and "sim_dt" in cfg:
        dt = float(cfg["decimation"]) * float(cfg["sim_dt"])
    hz = 1.0 / dt if dt > 0 else 0.0
    if abs(hz - require_hz) > 0.51:
        err.append(f"policy rate {hz:.2f} Hz (need {require_hz:g} Hz)")
    kd = cfg.get("joint_kd") or cfg.get("kd") or cfg.get("damping") or {}
    if isinstance(kd, dict):
        wheel_kds = [float(v) for k, v in kd.items() if "wheel" in str(k).lower()]
        if wheel_kds and max(wheel_kds) > max_wheel_kd + 1e-9:
            err.append(f"wheel kd={max(wheel_kds):g} > {max_wheel_kd}")
    elif isinstance(kd, (list, tuple)) and len(kd) >= 16:
        # last 4 joints are usually wheels in this robot
        w = max(float(x) for x in kd[-4:])
        if w > max_wheel_kd + 1e-9:
            err.append(f"wheel kd={w:g} > {max_wheel_kd}")
    return err


def warn_deploy(cfg: dict, *, action_std_warn: float = 0.3) -> list[str]:
    """Soft warnings (start anyway)."""
    w: list[str] = []
    std = cfg.get("mean_action_std")
    if std is None:
        std = cfg.get("action_std")
    if std is not None and float(std) >= action_std_warn:
        w.append(f"mean_action_std={float(std):g} >= {action_std_warn:g} (stability risk)")
    return w


def refuse_or_warn(policy: Path | str, cfg: dict, peer_hashes: dict | None = None) -> dict:
    """Return {hashes, errors, warnings}. errors non-empty => caller must refuse."""
    h = hashes(policy)
    err = check_deploy(cfg)
    if peer_hashes:
        for k in ("final_pt", "deploy_yaml"):
            if peer_hashes.get(k) and peer_hashes[k] != h[k]:
                err.append(f"{k} hash mismatch with Pi ({peer_hashes[k][:12]}… vs {h[k][:12]}…)")
    return {"hashes": h, "errors": err, "warnings": warn_deploy(cfg)}
