"""PPO training on the DHAV-Hy mjlab task (rsl_rl), plus TorchScript/ONNX export.

An experiment's policy.py may define ``train(env, exp, log_dir, device) -> nn.Module``
to replace the rsl_rl loop with its own trainer (see ``_train_custom``).

Heavy imports (mjlab, torch) happen inside functions so the rest of xfarm works
without the ``train`` extra. The task id and the module that registers it come
from config (train.task_id / train.task_module / paths.starter_dir).
"""

from __future__ import annotations

import importlib
import json
import math
import os
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .config import Config, is_placeholder
from .experiment import history_init_mode, load_hooks, set_dotted

ALGO_KEYS = ("learning_rate", "schedule", "gamma", "lam", "clip_param", "entropy_coef",
             "desired_kl", "num_learning_epochs", "num_mini_batches", "max_grad_norm",
             "value_loss_coef")


def _get(container: Any, key: str):
    if isinstance(container, dict):
        return container.get(key)
    return getattr(container, key, None)


def speed_first_terrain_levels(env, env_ids, terrain_after_vx: float, inner=None,
                               command_name: str = "twist", **inner_params):
    """Speed-first curriculum: terrain levels stay frozen until the speed curriculum's
    forward cap (``speed_levels``) reaches ``terrain_after_vx`` m/s, then the wrapped
    terrain curriculum (``inner``, normally ``terrain_levels_vel``) runs as usual."""
    import torch
    cap = getattr(env, "_xt_speed_cap_x", None)
    if cap is None:
        cap = env.command_manager.get_term(command_name).cfg.ranges.lin_vel_x[1]
    if float(cap) + 1e-6 < float(terrain_after_vx):
        levels = env.scene.terrain.terrain_levels.float()
        return {"mean": torch.mean(levels), "max": torch.max(levels), "gated": torch.tensor(1.0)}
    out = inner(env, env_ids, command_name=command_name, **inner_params)
    if isinstance(out, dict):
        out = {**out, "gated": torch.tensor(0.0)}
    return out


def _sub_terrains(env_cfg: Any) -> dict:
    terrain = getattr(getattr(env_cfg, "scene", None), "terrain", None)
    gen = getattr(terrain, "terrain_generator", None)
    return dict(getattr(gen, "sub_terrains", None) or {})


def apply_experiment(env_cfg: Any, agent_cfg: Any, exp: dict, report: dict | None = None) -> list[str]:
    """Map config.yaml knobs onto the mjlab env cfg and rsl_rl agent cfg.

    Unknown terms are skipped with a warning (returned), never silently.
    """
    warn: list[str] = []
    env_cfg.scene.num_envs = int(exp["task"]["num_envs"])

    a = exp["algo"]
    for k in ALGO_KEYS:
        if a.get(k) is not None:
            setattr(agent_cfg.algorithm, k, a[k])
    agent_cfg.max_iterations = int(a["max_iterations"])
    agent_cfg.num_steps_per_env = int(a["num_steps_per_env"])
    if a.get("seed") is not None:
        agent_cfg.seed = int(a["seed"])

    m = exp.get("model") or {}
    for net, key in ((agent_cfg.actor, "actor_hidden_dims"), (agent_cfg.critic, "critic_hidden_dims")):
        if m.get(key):
            net.hidden_dims = tuple(int(x) for x in m[key])
        if m.get("activation"):
            net.activation = m["activation"]
        if m.get("obs_normalization") is not None:
            net.obs_normalization = bool(m["obs_normalization"])
    if m.get("init_std") is not None and getattr(agent_cfg.actor, "distribution_cfg", None):
        agent_cfg.actor.distribution_cfg = {**agent_cfg.actor.distribution_cfg, "init_std": float(m["init_std"])}
    groups = dict(agent_cfg.obs_groups)
    if m.get("asymmetric_critic", True):
        if "critic" not in (env_cfg.observations or {}):
            warn.append("asymmetric_critic: task has no 'critic' obs group; critic uses actor obs")
            groups["critic"] = ("actor",)
        else:
            groups["critic"] = ("critic",)
    else:
        groups["critic"] = ("actor",)
    agent_cfg.obs_groups = groups

    cur = exp.get("curriculum") or {}
    curr = env_cfg.curriculum if env_cfg.curriculum is not None else {}
    from .rewards_map import s6_speed_fixes
    s6 = s6_speed_fixes(exp)
    sp_cfg = dict(cur.get("speed") or {})
    if s6 is not None:
        sp_cfg["x_max"] = s6["x_max"]
    if sp_cfg:
        term = curr.get("speed_levels")
        if term is None:
            warn.append("curriculum.speed: task has no 'speed_levels' curriculum")
        else:
            import inspect
            func = getattr(term, "func", None)
            # Defaults may carry another curriculum's keys, so keep only what func accepts.
            # With no callable func there is nothing to filter against: pass them all.
            known = inspect.signature(func).parameters if callable(func) else sp_cfg
            term.params = {**(term.params or {}), **{k: v for k, v in sp_cfg.items() if k in known}}
    if cur.get("terrain") is False:
        curr.pop("terrain_levels", None)
    sf = cur.get("speed_first") or {}
    if sf.get("enabled"):
        term = curr.get("terrain_levels")
        if term is None:
            warn.append("curriculum.speed_first: task has no 'terrain_levels' curriculum")
        elif "speed_levels" not in curr:
            warn.append("curriculum.speed_first: task has no 'speed_levels' curriculum to wait for")
        elif term.func is not speed_first_terrain_levels:
            term.params = {**(term.params or {}), "inner": term.func,
                           "terrain_after_vx": float(sf.get("terrain_after_vx", 2.0))}
            term.func = speed_first_terrain_levels

    ter = exp.get("terrain") or {}
    if ter.get("max_slope_deg") is not None:
        import math
        tan = math.tan(math.radians(float(ter["max_slope_deg"])))
        hit = 0
        for sub in _sub_terrains(env_cfg).values():
            rng = getattr(sub, "slope_range", None)
            if rng is not None:
                sub.slope_range = (float(rng[0]), round(tan, 4))
                hit += 1
        if not hit:
            warn.append("terrain.max_slope_deg: task terrain has no sub-terrain with slope_range")

    dr = exp.get("domain_rand") or {}
    ev = env_cfg.events
    from .randomisation import apply_section7, resolved
    w7, rep7 = apply_section7(env_cfg, dr)
    if dr.get("section7", True) is not False:  # 3.0: the 'unsupported' items, made real
        from .realism import apply_realism
        wr, repr_ = apply_realism(env_cfg, exp, resolved(dr))
        done = {k for k, v in repr_.items() if str(v).startswith("applied")}
        w7 = [w for w in w7 if not any(w.startswith(f"section7.{k} ") for k in done)] + wr
        rep7.update(repr_)
    warn += w7
    if report is not None:
        report["randomisation"] = rep7
    if dr.get("friction") is not None:
        if "foot_friction" in ev:
            ev["foot_friction"].params["ranges"] = tuple(dr["friction"])
        else:
            warn.append("domain_rand.friction: no 'foot_friction' event")
    com = dr.get("com_offset_m")
    if com is None and not dr.get("payload", False):
        com = 0.005  # +-5 mm COM band in training; the 7/14 cm payload COM is stress-only
    if dr.get("mass_alpha") is None and not dr.get("payload", False):
        dr = {**dr, "mass_alpha": [0.0, 0.0]}  # payload off in training: no added mass (stress-only)
    if com is not None or dr.get("mass_alpha") is not None:
        term = ev.get("base_inertia")
        if term is None:
            warn.append("domain_rand.com_offset_m/mass_alpha: no 'base_inertia' (payload) event")
        else:
            prm = dict(term.params or {})
            if com is not None:
                c = [float(com)] * 3 if isinstance(com, (int, float)) else [float(v) for v in com]
                for i, k in enumerate(("t1_range", "t2_range", "t3_range")):
                    prm[k] = (-c[i], c[i])     # pseudo-inertia t = COM shift in metres (body frame)
            if dr.get("mass_alpha") is not None:
                prm["alpha_range"] = tuple(float(v) for v in dr["mass_alpha"])  # mass x exp(2*alpha)
            term.params = prm
    if dr.get("push") is False:
        ev.pop("push_robot", None)
    elif "push_robot" in ev:
        if dr.get("push_interval_s"):
            ev["push_robot"].interval_range_s = tuple(dr["push_interval_s"])
        if dr.get("push_velocity"):
            ev["push_robot"].params["velocity_range"] = {k: tuple(v) for k, v in dr["push_velocity"].items()}

    from .gate_terms import apply_gate_terms
    from .rewards_map import apply_rewards, apply_tilt_termination
    if getattr(env_cfg, "rewards", None) is not None:
        warn += apply_gate_terms(env_cfg, exp)   # 3.0: terms first, so section-6 weights reach them
        from .cat import apply_cat, apply_warm_start
        warn += apply_cat(env_cfg, agent_cfg, exp)  # 3.0: Constraints as Terminations (opt-in)
        warn += apply_warm_start(agent_cfg, exp)    # 3.0: fine-tune: critic first, then actor
        from .terrain_set import apply_terrain_set
        warn += apply_terrain_set(env_cfg, exp)     # 3.0: stairs etc. (terrain_set: v3)
        from .intake import apply_bot_distribution
        warn += apply_bot_distribution(env_cfg, exp)     # after terrain_set: it can pick those terrains too
        warn += apply_rewards(env_cfg.rewards, exp)
    if getattr(env_cfg, "terminations", None) is not None:
        warn += apply_tilt_termination(env_cfg.terminations, exp)

    ov = exp.get("overrides") or {}
    for path, val in (ov.get("env") or {}).items():
        set_dotted(env_cfg, path, val)
    for path, val in (ov.get("agent") or {}).items():
        set_dotted(agent_cfg, path, val)
    return warn


def register_task(cfg: Config) -> str:
    task_id, module = cfg["train"]["task_id"], cfg["train"]["task_module"]
    if is_placeholder(task_id) or is_placeholder(module):
        raise SystemExit("set train.task_id and train.task_module in config/xfarm.yaml (see docs/ADMIN.md)")
    starter = cfg.get_path("paths", "starter_dir")
    if starter and str(starter) not in sys.path:
        sys.path.insert(0, str(starter))
    assets = cfg.get_path("paths", "assets_dir")
    if assets:
        os.environ.setdefault("DHAV_ASSETS_DIR", str(assets))
    import mjlab.tasks  # noqa: F401
    importlib.import_module(module)
    return task_id


def pick_device(device: str) -> str:
    if device and device != "auto":
        return device
    import torch
    return "cuda:0" if torch.cuda.is_available() else "cpu"


ENV_CLOSE_TIMEOUT_S = 60.0


def close_env(env, mode: str = "timeout", timeout_s: float | None = None, log=print) -> str:
    """Tear the simulator down after the export (policy + train_summary.json are on disk).

    ``skip``: do not call ``env.close()`` (split train jobs leave with ``os._exit`` right after);
    ``timeout``: call it in a daemon thread for at most ``timeout_s`` (default 60 s), then go
    on with a warning, so a hang in the teardown can never block the eval. Returns what happened:
    skipped / closed / failed / timeout."""
    from .osutil import call_with_timeout
    if mode == "skip":
        log("[xfarm] env.close() skipped (train job exits hard after the export)")
        return "skipped"
    t = float(ENV_CLOSE_TIMEOUT_S if timeout_s is None else timeout_s)
    finished, err = call_with_timeout(env.close, t)
    if not finished:
        log(f"[xfarm][warn] env.close() did not return within {t:g} s after export; skipped "
            "(policy + train_summary.json are already on disk)")
        return "timeout"
    if err is not None:
        log(f"[xfarm][warn] env.close() failed after export: {err}")
        return "failed"
    return "closed"


def train(cfg: Config, exp: dict, exp_dir: Path, out_dir: Path, device: str = "auto",
          time_limit_min: float | None = None, task_id: str | None = None,
          close: str = "timeout", close_timeout_s: float | None = None) -> dict:
    """Train, export and return a summary dict. Writes out_dir/{train,policy}/.

    ``close`` / ``close_timeout_s``: how the simulator is torn down after the export, see
    :func:`close_env` (``train.env_close_timeout_s`` in xfarm.yaml)."""
    if close_timeout_s is None:
        close_timeout_s = cfg["train"].get("env_close_timeout_s", ENV_CLOSE_TIMEOUT_S)
    t0 = time.time()
    from .intake import apply_card, load_card, saturation_settings
    card = load_card(exp_dir)
    if card:
        exp = apply_card(exp, card)
    device = pick_device(device or cfg["train"].get("device", "auto"))
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    default_task = register_task(cfg)
    task_id = task_id or exp["task"].get("task_id") or default_task

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
    from mjlab.utils.os import dump_yaml

    env_cfg, agent_cfg = load_env_cfg(task_id), load_rl_cfg(task_id)
    agent_cfg.logger = "tensorboard"
    agent_cfg.upload_model = False
    report: dict = {}
    warnings = apply_experiment(env_cfg, agent_cfg, exp, report)
    hooks = load_hooks(exp_dir / "policy.py")
    if hooks and hasattr(hooks, "configure_env"):
        env_cfg = hooks.configure_env(env_cfg, exp) or env_cfg
    if hooks and hasattr(hooks, "configure_agent"):
        agent_cfg = hooks.configure_agent(agent_cfg, exp) or agent_cfg
    for w in warnings:
        print(f"[xfarm][warn] {w}")
    env_cfg.seed = agent_cfg.seed

    log_dir = out_dir / "train"
    (log_dir / "params").mkdir(parents=True, exist_ok=True)
    dump_yaml(log_dir / "params" / "agent.yaml", asdict(agent_cfg))
    dump_yaml(log_dir / "params" / "env.yaml", asdict(env_cfg))

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    from .history_init import install_history_init
    hist_mode = history_init_mode(exp)
    n_hist = install_history_init(env, hist_mode)
    print(f"[xfarm] obs.history_init: {hist_mode} ({n_hist} history buffers)")
    from .slew import install_slew
    print(f"[xfarm] train_governor: {install_slew(env, exp)}")
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    from .nan_guard import NanGuardEnv, guard_config, guard_save
    gcfg = guard_config(cfg["train"], exp)
    if gcfg["nan_guard"]:
        env = NanGuardEnv(env, gcfg)
        print(f"[xfarm] nan_guard: on (stop at > {100 * gcfg['nan_guard_max_frac']:g}% of env-steps "
              f"for {gcfg['nan_guard_patience']} iterations)")
    obs_dim = int(env.get_observations()["actor"].shape[-1])
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    if hooks and callable(getattr(hooks, "train", None)):
        return _train_custom(hooks.train, env, exp, agent_cfg, env_cfg, runner_cls, log_dir, out_dir,
                             obs_dim, device, t0, time_limit_min, warnings, report,
                             close=close, close_timeout_s=close_timeout_s)
    runner = runner_cls(env, asdict(agent_cfg), str(log_dir), device)
    if card.get("resume"):      # continue a run: weights, optimizer and iteration count
        # A job trains from a temporary copy of the card and config, so look in the experiment's own folder too.
        found = [p for p in (Path(exp_dir) / card["resume"], cfg.root / "experiments" / str(exp.get("name")) / card["resume"]) if p.is_file()]
        if not found:
            raise FileNotFoundError(f"resume: no such checkpoint: {card['resume']}")
        runner.load(str(found[0]))
        print(f"[xfarm] resumed from {card['resume']} at iteration {getattr(runner, 'current_learning_iteration', '?')}", flush=True)
    _write_deploy_descriptor(env, runner_cls, log_dir, agent_cfg.clip_actions)  # no-op if the runner wrote it
    single_log_writer(runner)
    guard_save(runner)
    from .train_metrics import instrument, write_health
    from .saturation import attach
    metrics_path = instrument(runner, log_dir, exp, on_row=attach(saturation_settings(card), log_dir, runner.save))

    total = int(agent_cfg.max_iterations)
    loop = run_chunks(runner, total, log_dir, (time_limit_min or 0) * 60, t0, warnings)
    done = loop["iterations"]
    hl = write_health(log_dir)
    for f in hl["flags"]:
        print(f"[xfarm][health] {f['metric']}={f['value']}: {f['message']}")
    ckpt = log_dir / f"model_{done}.pt"
    if hasattr(runner, "current_learning_iteration"):
        runner.current_learning_iteration = done  # the saved `iter` = the exported iteration (also after a fallback)
    runner.save(str(ckpt))  # after any NaN-guard fallback restore: these are the weights export() writes
    pruned = prune_checkpoints(log_dir, keep=cfg["train"].get("keep_checkpoints", 1), final=ckpt)
    close_log_writer(runner)
    info = export(runner, log_dir, out_dir / "policy", obs_dim, exp=exp)
    info.update(exported_checkpoint_info(ckpt, out_dir, done))
    summary = {"iterations": done, "planned_iterations": total,
               "stopped_early": loop["stopped_early"], "stop_reason": loop["stop_reason"],
               "train_error": loop["train_error"], "policy_source": loop["policy_source"],
               "nan_guard": (env.totals() if hasattr(env, "totals") else None) if gcfg["nan_guard"] else None,
               "num_envs": env_cfg.scene.num_envs, "device": device,
               "train_seconds": round(time.time() - t0, 1), "checkpoint": ckpt.relative_to(out_dir).as_posix(),
               "task_id": task_id, "stack": stack_versions(device),
               "warnings": warnings, "randomisation": report.get("randomisation"),
               "metrics": str(metrics_path.relative_to(out_dir)), "health": {"ok": hl["ok"], "flags": hl["flags"]},
               **info}
    summary = {"trainer": "rsl_rl", **summary, "checkpoints_pruned": pruned}
    # written before env.close(): a crash/hang in the simulator teardown cannot lose it
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    close_env(env, close, close_timeout_s)
    return summary


FIRST_CHUNK = 10  # small first learn() call: a checkpoint exists early, so an early crash keeps a policy


def _ck_iter(q: Path) -> int:
    try:
        return int(q.stem.split("_")[-1])
    except ValueError:
        return -1


def _fallback_policy(runner, log_dir: Path, done: int, iters: int) -> tuple[int, str] | None:
    """Pick the policy to export after a crash / guard stop: the in-memory snapshot of the last
    healthy iteration, else the newest checkpoint with finite weights, else the current weights
    if finite and at least one PPO update ran. Returns (iterations, source) or None."""
    from .nan_guard import checkpoint_finite, params_finite, restore
    good = getattr(runner, "_xfarm_good", None)
    if good:
        restore(runner, good[1])
        if params_finite(runner):
            return int(good[0]), f"last healthy iteration ({good[0]})"
    for ck in sorted((q for q in Path(log_dir).glob("model_*.pt") if _ck_iter(q) >= 0), key=_ck_iter, reverse=True):
        if checkpoint_finite(ck):
            runner.load(str(ck))
            if params_finite(runner):
                return _ck_iter(ck), f"checkpoint {ck.name}"
        print(f"[xfarm][warn] {ck.name} has non-finite weights; trying an older one")
    if iters > 0 and params_finite(runner):
        return iters, "current weights"
    return None


def run_chunks(runner, total: int, log_dir: Path, limit_s: float = 0, t0: float | None = None,
               warnings: list | None = None) -> dict:
    """Call ``runner.learn`` in chunks (first one <= FIRST_CHUNK iterations, then min(50, total//10)).

    A crash or a NaN-guard stop keeps the last good policy (see ``_fallback_policy``); a crash
    before any usable policy raises RuntimeError with the reason (the job then fails cleanly)."""
    from .nan_guard import NanGuardStop
    t0 = time.time() if t0 is None else t0
    warnings = warnings if warnings is not None else []
    chunk = max(1, min(50, total // 10 or 1))
    out = {"iterations": 0, "stopped_early": False, "train_error": None, "stop_reason": None,
           "policy_source": "final weights"}
    done, first = 0, True
    while done < total:
        n = min(chunk if not first else min(chunk, FIRST_CHUNK), total - done)
        try:
            runner.learn(num_learning_iterations=n, init_at_random_ep_len=first)
        except Exception as e:  # noqa: BLE001 - e.g. rsl_rl NaN check: keep the last good policy
            iters = int(getattr(runner, "_xfarm_iters", done) or 0)
            if isinstance(e, NanGuardStop):
                out["stop_reason"] = str(e)
                print(f"[xfarm][warn] {e}; stopping after {iters}/{total} iterations")
                warnings.append(f"training stopped early: {e}")
            else:
                out["train_error"] = f"{type(e).__name__}: {str(e)[:300]}"
                print(f"[xfarm][warn] training crashed after {iters}/{total} iterations ({out['train_error']})")
            pick = _fallback_policy(runner, log_dir, done, iters)
            if pick is None:
                why = out["stop_reason"] or out["train_error"]
                raise RuntimeError(f"training failed after {iters} iteration(s) with no usable policy "
                                   f"(no checkpoint, weights non-finite or no PPO update): {why}") from e
            done, out["policy_source"] = pick
            print(f"[xfarm] exporting the {out['policy_source']} ({done} iterations)")
            if out["train_error"]:
                warnings.append(f"training crashed after {iters} iterations: {out['train_error']}; "
                                f"exported the {out['policy_source']}")
            out["stopped_early"] = True
            break
        first = False
        done += n
        runner.current_learning_iteration = done  # rsl_rl stores the last index; advance past it
        if limit_s and time.time() - t0 > limit_s and done < total:
            print(f"[xfarm] time limit reached after {done}/{total} iterations")
            out["stopped_early"] = True
            break
    from .nan_guard import params_finite
    if not out["stopped_early"] or out["policy_source"] == "final weights":
        if not params_finite(runner):  # finished, but the final weights are NaN: fall back
            pick = _fallback_policy(runner, log_dir, done, done)
            if pick is None:
                raise RuntimeError("training finished with non-finite policy weights and no finite checkpoint")
            done, out["policy_source"] = pick
            out["stopped_early"] = True
            out["stop_reason"] = out["stop_reason"] or "unstable: final policy weights were non-finite"
            warnings.append(out["stop_reason"] + f"; exported the {out['policy_source']}")
    out["iterations"] = done
    return out


def single_log_writer(runner) -> None:
    """rsl_rl's ``learn()`` opens a new TensorBoard SummaryWriter (a new tfevents file) and
    re-stores the code state (git diffs) on every call; xfarm calls it once per chunk of <= 50 iterations.
    Keep the first writer for the whole run, and keep it open between chunks."""
    lg = getattr(runner, "logger", None)
    if lg is None or not hasattr(lg, "init_logging_writer") or getattr(lg, "_xfarm_single", False):
        return
    init, stop = lg.init_logging_writer, getattr(lg, "stop_logging_writer", None)

    def init_once(*a, **k):  # (a 2nd real call would also fail: it pops cfg["logger"]["class_name"])
        if not getattr(lg, "_xfarm_inited", False):
            lg._xfarm_inited = True
            return init(*a, **k)

    def stop_noop(*a, **k):  # closed by close_log_writer() at the end of training
        return None
    lg.init_logging_writer = init_once
    if stop is not None:
        lg.stop_logging_writer = stop_noop
    lg._xfarm_stop = stop
    lg._xfarm_single = True


def close_log_writer(runner) -> None:
    lg = getattr(runner, "logger", None)
    w = getattr(lg, "writer", None)
    stop = getattr(lg, "_xfarm_stop", None)
    try:
        if stop is not None:
            stop()
        if w is not None and hasattr(w, "close"):
            w.close()
    except Exception as e:  # noqa: BLE001
        print(f"[xfarm][warn] closing the training log writer: {e}")


def stack_versions(device: str = "cpu") -> dict:
    """Package versions + GPU of the training process (for the shipped MODEL_CARD.md)."""
    import platform
    from importlib import metadata
    out: dict = {}
    for name in ("mjlab", "mujoco", "mujoco-warp", "warp-lang", "rsl-rl-lib", "torch", "numpy"):
        try:
            out[name] = metadata.version(name)
        except Exception:  # noqa: BLE001
            pass
    out["python"] = platform.python_version()
    if str(device).startswith("cuda"):
        try:
            import torch
            out["gpu"] = torch.cuda.get_device_name(0)
        except Exception:  # noqa: BLE001
            pass
    return out


def exported_checkpoint_info(ckpt: Path, out_dir: Path, iteration: int) -> dict:
    """train_summary.json fields tying the raw checkpoint to the exported TorchScript policy."""
    info: dict = {"exported_checkpoint": Path(ckpt).relative_to(out_dir).as_posix(),
                  "exported_iteration": int(iteration)}
    try:
        from .ship import sha256
        info["exported_checkpoint_sha256"] = sha256(ckpt)
        pol = out_dir / "policy" / "final.pt"
        if pol.is_file():
            info["policy_sha256"] = sha256(pol)
    except OSError as e:
        print(f"[xfarm][warn] checkpoint hash: {e}")
    return info


def prune_checkpoints(log_dir: Path, keep=1, final: Path | None = None) -> int:
    """Keep the newest ``keep`` ``model_<it>.pt`` (``train.keep_checkpoints``, default 1; ``all``/None/0
    keeps every one) plus ``final`` (the exported iteration, which ``xfarm ship`` copies). Also drops ``model_<n-1>.pt`` when ``model_<n>.pt`` is
    the final save of the same weights (rsl_rl names its end-of-chunk save by the last
    iteration index, xfarm by the iteration count). Returns how many files were removed."""
    def it(q):
        try:
            return int(q.stem.split("_")[-1])
        except ValueError:
            return -1
    ck = sorted((q for q in Path(log_dir).glob("model_*.pt") if it(q) >= 0), key=it)
    removed = 0
    if final is not None and Path(final).is_file():
        twin = Path(log_dir) / f"model_{it(Path(final)) - 1}.pt"
        if twin in ck and twin != Path(final):
            twin.unlink()
            ck.remove(twin)
            removed += 1
    if keep in (None, "all", 0, "0") or not str(keep).isdigit():
        return removed
    old = [q for q in ck[:-int(keep)] if final is None or q != Path(final)]
    for q in old:
        q.unlink()
        removed += 1
    return removed


def _write_deploy_descriptor(env, runner_cls, log_dir: Path, clip_actions) -> bool:
    """Custom trainers never build the task's runner, which is what normally writes
    params/deploy.yaml. Reuse the runner module's ``dump_deploy_descriptor`` if it has one."""
    if (log_dir / "params" / "deploy.yaml").is_file():
        return True
    mod = sys.modules.get(getattr(runner_cls, "__module__", ""), None)
    dump = getattr(mod, "dump_deploy_descriptor", None)
    if not callable(dump):
        print("[xfarm][warn] task runner has no dump_deploy_descriptor; no params/deploy.yaml")
        return False
    try:
        uenv = getattr(env, "unwrapped", env)
        n_obs = sum(int(math.prod(d)) for d in uenv.observation_manager.group_obs_term_dim["actor"])
        hist = int(getattr(uenv.cfg.observations["actor"], "history_length", None) or 1)
        dump(uenv, str(log_dir), num_one_step_obs=n_obs // max(1, hist), raw_action_clip=clip_actions)
    except Exception as e:  # noqa: BLE001 - descriptor is best-effort, as in the runner
        print(f"[xfarm][warn] params/deploy.yaml not written: {e}")
    return (log_dir / "params" / "deploy.yaml").is_file()


def _train_custom(train_fn, env, exp: dict, agent_cfg, env_cfg, runner_cls, log_dir: Path, out_dir: Path,
                  obs_dim: int, device: str, t0: float, time_limit_min, warnings: list, report: dict,
                  close: str = "timeout", close_timeout_s: float | None = None) -> dict:
    """policy.py ``train(env, exp, log_dir, device) -> nn.Module`` replaces the rsl_rl loop.

    ``env`` is the RslRlVecEnvWrapper (history init installed). ``exp['algo']`` carries
    ``max_iterations`` and ``time_limit_min`` (budget in minutes; None = unlimited); honouring
    them is up to the trainer. The returned module maps actor obs [N, obs_dim] to actions
    [N, act_dim] and must include any obs normalisation; it is exported like PPO."""
    _write_deploy_descriptor(env, runner_cls, log_dir, getattr(agent_cfg, "clip_actions", None))
    exp.setdefault("algo", {})
    exp["algo"]["time_limit_min"] = time_limit_min
    exp["algo"].setdefault("max_iterations", int(getattr(agent_cfg, "max_iterations", 0) or 0))
    print(f"[xfarm] custom trainer: policy.py train() (obs_dim={obs_dim}, device={device})")
    actor = train_fn(env, exp, log_dir, device)
    if actor is None:
        raise RuntimeError("policy.py train() returned None; it must return the actor nn.Module")
    from .nan_guard import module_finite
    if not module_finite(actor):
        raise RuntimeError("policy.py train() returned an actor with non-finite (NaN/Inf) weights; not exporting it")
    nan = env.totals() if hasattr(env, "totals") and callable(getattr(env, "take_counts", None)) else None
    if nan is not None:
        env.take_counts()
        nan = env.totals()
    try:
        from .train_metrics import write_health
        hl = write_health(log_dir)
    except Exception:  # noqa: BLE001 - no rsl_rl metrics for custom trainers
        hl = {"ok": True, "flags": []}
    if nan and nan.get("nan_envs"):
        from .train_metrics import STABILITY_HINT
        hl = {**hl, "ok": False, "flags": [*hl.get("flags", []), {
            "metric": "nan_envs", "value": nan["nan_envs"], "band": [None, 0],
            "message": f"nan_guard sanitised {nan['nan_envs']} non-finite env-steps "
                       f"({100 * nan['nan_env_frac']:.2f} %) during custom training. {STABILITY_HINT}"}]}
        warnings.append(f"nan_guard: {nan['nan_envs']} non-finite env-steps during custom training")
    info = export_module(actor, log_dir, out_dir / "policy", obs_dim, exp=exp)
    summary = {"trainer": "custom", "iterations": None,
               "planned_iterations": exp["algo"].get("max_iterations"), "stopped_early": False,
               "nan_guard": nan,
               "num_envs": env_cfg.scene.num_envs, "device": device,
               "train_seconds": round(time.time() - t0, 1), "checkpoint": None,
               "warnings": warnings, "randomisation": report.get("randomisation"), "metrics": None,
               "health": {"ok": hl.get("ok", True), "flags": hl.get("flags", [])}, **info}
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    close_env(env, close, close_timeout_s)
    return summary


def export_module(actor, log_dir: Path, dest: Path, obs_dim: int, exp: dict | None = None) -> dict:
    """Export a bare actor module (custom trainers) the same way ``export`` does for PPO:
    TorchScript policy.pt + final.pt, best-effort ONNX, deploy.yaml/agent.yaml from params."""
    import copy

    import torch

    dest.mkdir(parents=True, exist_ok=True)
    m = actor if isinstance(actor, torch.jit.ScriptModule) else copy.deepcopy(actor).to("cpu").eval()
    dummy = torch.zeros(1, obs_dim)
    if isinstance(m, torch.jit.ScriptModule):
        ts = m
    else:
        try:
            ts = torch.jit.script(m)
        except Exception as e:  # noqa: BLE001 - fall back to tracing
            print(f"[xfarm] torch.jit.script failed ({type(e).__name__}); tracing instead")
            with torch.no_grad():
                ts = torch.jit.trace(m, dummy)
    ts.save(str(dest / "policy.pt"))
    shutil.copy2(dest / "policy.pt", dest / "final.pt")
    onnx_ok = True
    try:
        torch.onnx.export(m, dummy, str(dest / "policy.onnx"), export_params=True, opset_version=18,
                          verbose=False, input_names=["obs"], output_names=["actions"],
                          dynamic_axes={}, dynamo=False)
    except Exception as e:  # noqa: BLE001 - onnx is optional
        onnx_ok = False
        print(f"[xfarm][warn] ONNX export failed: {e}")
    return _finish_export(log_dir, dest, obs_dim, onnx_ok, exp)


def export(runner, log_dir: Path, dest: Path, obs_dim: int, exp: dict | None = None) -> dict:
    """policy.pt (TorchScript) + policy.onnx + deploy.yaml + agent.yaml, loadable by envsuite.

    deploy.yaml gains ``commands`` (vx/vy/yaw max at full stick, from the speed
    curriculum), ``history_init`` (``obs.history_init``, read by envsuite >= 1.2.1) and
    ``history_backfill_first_frame`` (envsuite v1.1/v1.2). ``xfarm export`` builds the full submission folder."""
    dest.mkdir(parents=True, exist_ok=True)
    runner.export_policy_to_jit(str(dest), "policy.pt")
    shutil.copy2(dest / "policy.pt", dest / "final.pt")  # final.pt = submitted policy; policy.pt = alias
    onnx_ok = True
    try:
        runner.export_policy_to_onnx(str(dest), "policy.onnx")
    except Exception as e:  # noqa: BLE001 - onnx is optional
        onnx_ok = False
        print(f"[xfarm][warn] ONNX export failed: {e}")
    return _finish_export(log_dir, dest, obs_dim, onnx_ok, exp)


def _finish_export(log_dir: Path, dest: Path, obs_dim: int, onnx_ok: bool, exp: dict | None) -> dict:
    for name in ("deploy.yaml", "agent.yaml"):
        src = log_dir / "params" / name
        if src.is_file():
            shutil.copy2(src, dest / name)
    dy = dest / "deploy.yaml"
    if dy.is_file():
        import yaml

        from .export import finalize_deploy
        dep, src = finalize_deploy(yaml.safe_load(dy.read_text(encoding="utf-8")) or {}, log_dir.parent, exp)
        dy.write_text(yaml.safe_dump(dep, sort_keys=False), encoding="utf-8")
        print(f"[xfarm] deploy.yaml commands {dep['commands']} ({src})")
    info = {"policy_dir": "policy", "obs_dim": obs_dim, "onnx": onnx_ok,
            "deploy_yaml": (dest / "deploy.yaml").is_file()}
    try:
        from envsuite import contract
        info["contract_obs_dim"] = int(contract.OBS_DIM)
        if obs_dim != contract.OBS_DIM and not info["deploy_yaml"]:
            print(f"[xfarm][warn] actor obs {obs_dim} != envsuite OBS_DIM {contract.OBS_DIM} and no deploy.yaml")
    except Exception:  # noqa: BLE001
        pass
    return info
