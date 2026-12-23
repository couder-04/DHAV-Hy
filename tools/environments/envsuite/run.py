"""Run one scenario (all its trials) and collect detailed metrics.

The public entry points are ``envsuite.evaluate`` and the ``envsuite`` CLI.
"""

from __future__ import annotations

import json
import time
import zlib
from pathlib import Path

from .render import ensure_gl_backend

ensure_gl_backend()

import mujoco  # noqa: E402

from dataclasses import replace  # noqa: E402

from .metrics import env_metrics, trial_metrics  # noqa: E402
from .scenarios import get_env, is_builtin, resolve_trial, trial_terrain  # noqa: E402
from .sim import build_model, run_trial  # noqa: E402
from .suites import CommandLimits, get_profile, history_init_choice  # noqa: E402


def effective_contract(contract, profile, history_init: str | None):
    """The policy contract with the suite's history-init rule applied."""
    hi = history_init_choice(history_init, profile)
    if hi == "deploy":
        return contract, hi
    return replace(contract, backfill_first_frame=(hi == "current"),
                   standing_fill=(hi == "standing")), hi


def check_policy_rate(contract, profile) -> None:
    if profile.require_policy_hz is None:
        return
    hz = 1.0 / float(contract.policy_dt)
    if abs(hz - profile.require_policy_hz) > 1e-6:
        raise ValueError(f"suite {profile.version} runs policies at {profile.require_policy_hz:g} Hz "
                         f"(policy_dt 0.02 s); the policy contract says policy_dt={contract.policy_dt} "
                         f"({hz:g} Hz)")


def env_allowed(env_id: str, profile) -> bool:
    """May ``env_id`` run under ``profile``? Its suite scenarios, every farm-only name
    (courses) and any builtin some farm references with ``uses:`` (farm_real runs the
    v1.1 ``steps_10cm`` and the farm-only ``hard_stop_flat`` under the v1.2.2 rules)."""
    if env_id in profile.env_ids or not is_builtin(env_id):
        return True
    from .farms import find_env
    return find_env(env_id) is not None


HEADLINE = ("fell", "termination_reason", "episode_length_s", "forward_speed_mps",
            "max_forward_speed_mps", "max_stable_speed_mps", "rmse_vx", "rmse_vy",
            "rmse_yaw_rate", "cot", "joint_limit_violation_steps", "course_progress_frac")


def evaluate_env(env_id: str, policy, cfg, out_dir: Path | None, video: bool, vid_cfg: dict,
                 seed: int, quiet: bool = False, video_path: Path | None = None,
                 metrics_path: Path | None = None, *, suite: str | None = None,
                 cmd_limits: CommandLimits | None = None, history_init: str | None = None,
                 mrs: float | None = None, step_log_path: Path | None = None) -> dict:
    """Run every trial of ``env_id``. Writes ``metrics.json`` (and ``video.mp4``)
    into ``out_dir`` unless explicit ``metrics_path`` / ``video_path`` are given.

    ``suite`` (default: the latest) selects the physics rules; ``cmd_limits``
    scales RC-style envs; ``history_init`` overrides the suite's reset rule.
    v1.2: ``mrs`` (max reliable speed) resolves "mrs"-mode envs and every trial
    gets point metrics (``trials[i]["v12"]``); ``step_log_path`` writes the
    per-step record of every trial to one .npz file."""
    profile = get_profile(suite)
    if not env_allowed(env_id, profile):
        raise ValueError(f"{env_id!r} is not part of suite {profile.version} and no farm references it")
    env = get_env(env_id)
    cmd_limits = cmd_limits or profile.command_limits()
    contract, hist = effective_contract(policy.contract, profile, history_init)
    check_policy_rate(contract, profile)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    video_path = video_path or (out_dir / "video.mp4" if out_dir is not None else None)
    metrics_path = metrics_path or (out_dir / "metrics.json" if out_dir is not None else None)
    writer = None
    if video and video_path is not None:
        from .render import VideoWriter
        Path(video_path).parent.mkdir(parents=True, exist_ok=True)
        writer = VideoWriter(video_path, vid_cfg["width"], vid_cfg["height"], vid_cfg["fps"])
    t0 = time.time()
    results, logs = [], []
    v12 = profile.v12_rules
    step_trials: list[dict] = []
    rec_meta: dict = {}
    try:
        for i, trial0 in enumerate(env.trials):
            trial = (resolve_trial(env, trial0, cmd_limits.scale(), mrs=mrs) if v12
                     else resolve_trial(env, trial0, cmd_limits.scale()))
            model = build_model(cfg, env, trial.payload,
                                offscreen=(vid_cfg["width"], vid_cfg["height"]),
                                profile=profile, joint_names=contract.joint_names,
                                **({"terrain": trial_terrain(env, trial)} if v12 else {}))
            recorder = None
            if v12:
                from .sim import Robot, apply_hw_limits
                from .steplog import StepRecorder
                c_hw = apply_hw_limits(contract, profile)
                recorder = StepRecorder(model, Robot(model, c_hw), c_hw)
            if writer is not None:
                writer.new_trial()
            trial_seed = (seed * 7919 + zlib.crc32(f"{env_id}/{trial.name}".encode())) & 0x7FFFFFFF
            log = run_trial(model, env, trial, policy, contract, video=writer, rng_seed=trial_seed,
                            profile=profile, recorder=recorder)
            logs.append(log)
            results.append(trial_metrics(env, trial, log))
            if v12:
                from .metrics_v12 import point_metrics
                results[-1]["v12"] = point_metrics(env, trial, log)
                if step_log_path is not None:
                    rec_meta = recorder.meta()
                    step_trials.append({"name": trial.name, "seed": seed, "steps": log.steps,
                                        "termination": log.termination, "meta": trial.meta})
                log.steps = {}
            if not quiet:
                r = results[-1]
                print(f"  [{env_id}/{trial.name}] {r['termination_reason']:<13s} "
                      f"t={r['episode_length_s']:6.2f}s  vx={r.get('mean_vx_mps')}  "
                      f"cot={r.get('cot')}", flush=True)
    finally:
        if writer is not None:
            writer.close()
    if v12 and step_log_path is not None and step_trials:
        from .steplog import write_npz
        write_npz(step_log_path, step_trials, {**rec_meta, "env_id": env_id, "seed": seed,
                                               "suite_version": profile.version,
                                               "policy_dt": logs[0].dt})
    head = env_metrics(env, results, logs)
    sim_dt = model.opt.timestep
    doc = {
        "suite_version": profile.version,
        "env_id": env_id,
        "env_digest": env.digest(),
        "title": env.title,
        "policy": {"spec": getattr(policy, "name", str(policy)), "kind": getattr(policy, "kind", "python"),
                   "contract": policy.contract.source, "num_obs": policy.contract.num_obs},
        "seed": seed,
        "command_mode": env.command_mode,
        "sim": {"engine": "mujoco", "mujoco_version": mujoco.__version__, "sim_dt": sim_dt,
                "policy_dt": logs[0].dt, "decimation": int(round(logs[0].dt / sim_dt)),
                "history_init": hist,
                "torque_limit_nm": logs[0].torque_limit, "velocity_limit_rads": logs[0].velocity_limit},
        "metrics": head,
        "trials": results,
        "wall_time_s": round(time.time() - t0, 2),
        "video": Path(video_path).name if writer is not None else None,
    }
    if v12 and mrs is not None and env.command_mode == "mrs":
        doc["mrs_mps"] = mrs
    if v12 and step_log_path is not None:
        doc["step_log"] = Path(step_log_path).name
    if env.command_mode == "rc":
        doc["command_limits"] = cmd_limits.to_dict()
    if metrics_path is not None:
        Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
        Path(metrics_path).write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return doc
