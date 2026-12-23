"""``xfarm ship``: save a trained + evaluated run in the organiser repo's ``submission/`` layout.

The organiser eval (``scripts/eval_hs_dhav1w.sh submission/final.pt``) loads ``final.pt`` as
TorchScript, with no code from the repo, and reads the contract from ``submission/deploy.yaml``.
So ship copies, all from ONE run:

    <out>/<exp>__<run_id>/submission/final.pt      the evaluated TorchScript policy, policy/final.pt
    <out>/<exp>__<run_id>/submission/final_weights.pt  byte copy of train/model_<N>.pt (the exported iteration)
    <out>/<exp>__<run_id>/submission/deploy.yaml   train/params/deploy.yaml (schema v2, as the runner wrote it)
    <out>/<exp>__<run_id>/submission/agent.yaml    train/params/agent.yaml
    <out>/<exp>__<run_id>/submission/MODEL_CARD.md filled from the run's own records
    <out>/<exp>__<run_id>/SHIP.json                hashes + provenance (outside submission/)

and refuses (``ShipError``) whenever the folder would load differently from what was evaluated.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import yaml

from . import __version__

# organiser order: legs FL, FR, RL, RR; per leg hip, thigh, calf, wheel
ORG_JOINTS = [f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf", "wheel")]
ACTION_DIM = 16
SUBMISSION_FILES = ("final.pt", "final_weights.pt", "deploy.yaml", "agent.yaml", "MODEL_CARD.md")
CARD_HEADINGS = ("## Overview", "## Interfaces", "## Training", "## Artifacts", "## Evaluation",
                 "## Known limitations", "## Reproducing", "## Provenance")
VEL_TOL = 1e-6
WEIGHT_TOL = 1e-6
FORWARD_TOL = 1e-5
PLAIN_ACTORS = ("MLPModel", "rsl_rl.models:MLPModel", "rsl_rl.models.mlp_model:MLPModel")
PLAIN_ALGOS = ("PPO", "rsl_rl.algorithms:PPO", "rsl_rl.algorithms.ppo:PPO")
EVAL_TIMEOUT_S = 3600


class ShipError(RuntimeError):
    pass


# ---------------------------------------------------------------- small helpers
class _Lenient(yaml.SafeLoader):
    """safe_load that reads ``!!python/tuple`` & co. as plain lists/maps (mjlab dumps them)."""


def _py_tag(loader, suffix, node):
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    return loader.construct_scalar(node)


_Lenient.add_multi_constructor("tag:yaml.org,2002:python/", _py_tag)


def load_yaml(p: Path) -> dict:
    try:
        return yaml.load(Path(p).read_text(encoding="utf-8"), Loader=_Lenient) or {}
    except (OSError, yaml.YAMLError) as e:
        raise ShipError(f"cannot read {p}: {e}") from e


def _json(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_of(p: Path) -> int | None:
    try:
        return int(Path(p).stem.split("_")[-1])
    except ValueError:
        return None


# ---------------------------------------------------------------- run resolution
def resolve_run(cfg, ref: str, fetch=None) -> Path:
    """Run folder for a path, ``exp/id`` or (prefix of) a run/job id; fetches a finished job
    that is not local yet (same path as ``xfarm collect``)."""
    from .publish import PublishError, find_run
    try:
        return find_run(cfg, ref)
    except PublishError as first:
        if fetch is None:
            fetch = _fetch_job
        try:
            fetch(cfg, ref)
        except Exception as e:  # noqa: BLE001 - queue / transport errors -> one clear message
            raise ShipError(f"{first}; fetching job {ref!r} failed: {e}") from e
        try:
            return find_run(cfg, ref)
        except PublishError as e:
            raise ShipError(f"{e} (even after fetching job {ref!r})") from e


def _fetch_job(cfg, ref: str) -> None:
    from .cli import _store
    from .runners import get_runner
    from .worker import finish
    st = _store(cfg)
    job = st.get(ref)
    if job["state"] == "claimed":
        job = st.update(job["id"], cfg.worker_name, state="running", owner_check=False)
    finish(cfg, st, job, cfg.worker_name, get_runner(job["target"], cfg), "done")


def current_suite(cfg) -> str | None:
    sv = None
    try:
        sv = cfg["envsuite"].get("suite_version")
    except Exception:  # noqa: BLE001
        pass
    if not sv:
        try:
            import envsuite
            sv = envsuite.SUITE_VERSION
        except Exception:  # noqa: BLE001
            sv = None
    return sv


def pick_results(run: Path, suite: str | None, policy_sha: str | None) -> tuple[dict, Path | None]:
    """The eval of THIS run's exported policy on ``suite`` (eval/, eval-*/ folders)."""
    best: tuple[dict, Path | None] = ({}, None)
    for p in sorted(run.glob("eval*/results.json")):
        r = _json(p)
        if not r:
            continue
        if not best[0]:
            best = (r, p)
        sha = (r.get("policy") or {}).get("sha256")
        if r.get("suite_version") == suite and (policy_sha is None or sha in (None, policy_sha)):
            return r, p
    return best


# ---------------------------------------------------------------- run files
def run_files(run: Path) -> dict:
    summ = _json(run / "train_summary.json")
    if not summ:
        raise ShipError(f"{run}: no train_summary.json (not a finished training run)")
    if summ.get("trainer") not in (None, "rsl_rl"):
        raise ShipError(f"{run}: trained by the experiment's own train() hook ({summ.get('trainer')}); "
                        "there is no rsl_rl checkpoint the organiser loader can read. Train it with the "
                        "rsl_rl runner, or port the trainer into the dark fork first.")
    rel = summ.get("exported_checkpoint") or summ.get("checkpoint")
    if not rel:
        raise ShipError(f"{run}: train_summary.json records no checkpoint")
    ckpt = run / rel
    it = summ.get("exported_iteration", _iter_of(ckpt))
    files = {"checkpoint": ckpt, "deploy": run / "train" / "params" / "deploy.yaml",
             "agent": run / "train" / "params" / "agent.yaml", "env": run / "train" / "params" / "env.yaml",
             "policy": run / "policy" / "final.pt"}
    missing = [f"{k}: {v}" for k, v in files.items() if k != "env" and not v.is_file()]
    if missing:
        have = sorted(q.name for q in (run / "train").glob("model_*.pt"))
        raise ShipError(f"{run}: missing " + "; ".join(missing)
                        + f" (checkpoints on disk: {have or 'none'}; collect the run again if they were not fetched)")
    return {**files, "summary": summ, "iteration": it}


# ---------------------------------------------------------------- checks
def _load_ckpt(p: Path) -> dict:
    import torch
    try:
        ck = torch.load(str(p), map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - rsl_rl stores `infos`; this is our own run's file
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise ShipError(f"{p.name}: not an rsl_rl checkpoint dict (the organiser loader would treat it as TorchScript)")
    if "model_state_dict" in ck and "actor_state_dict" not in ck:
        raise ShipError(f"{p.name}: legacy 'model_state_dict' checkpoint; the organiser loader rejects it")
    if not isinstance(ck.get("actor_state_dict"), dict):
        raise ShipError(f"{p.name}: no actor_state_dict")
    return ck


def mlp_layers(actor_sd: dict) -> list[int]:
    idx = sorted({int(k.split(".")[1]) for k in actor_sd if k.startswith("mlp.") and k.endswith(".weight")})
    if not idx:
        raise ShipError("actor_state_dict has no mlp.<i>.weight keys (the organiser loader needs them)")
    return idx


def check_finite(actor_sd: dict) -> list[str]:
    import torch
    bad = [k for k, v in actor_sd.items() if torch.is_tensor(v) and v.is_floating_point()
           and not bool(torch.isfinite(v).all())]
    if bad:
        raise ShipError(f"non-finite actor weights in {', '.join(bad)}; refusing to ship")
    return []


def port_hint(class_names: list[str], extra_keys: list[str]) -> str:
    mods = sorted({c.split(":")[0] for c in class_names if ":" in c})
    files = [m.replace(".", "/") + ".py" for m in mods if m.startswith("xfarm")]
    names = ", ".join(c.split(":")[-1] for c in class_names) or "the custom modules"
    lines = [
        f"port {', '.join(files) or 'the custom actor/algorithm code'} ({names}) into the dark fork's "
        "runner package (xterra_loco/mjlab/rl/, next to runner.py) so its trainer can build it",
        "set agent.yaml actor.class_name / algorithm.class_name to the ported classes",
        "make sure the inference path is still mlp.<i>.* only (the organiser eval rebuilds a plain "
        "nn.Sequential and drops every other key)",
    ]
    if extra_keys:
        lines.append(f"extra actor keys the organiser loader would ignore: {', '.join(sorted(extra_keys)[:8])}")
    return "; ".join(lines)


def check_architecture(agent: dict, actor_sd: dict) -> dict:
    actor = agent.get("actor") or {}
    algo = agent.get("algorithm") or {}
    custom: list[str] = []
    a_cls, g_cls = str(actor.get("class_name") or "MLPModel"), str(algo.get("class_name") or "PPO")
    if a_cls not in PLAIN_ACTORS:
        custom.append(a_cls)
    if g_cls not in PLAIN_ALGOS:
        custom.append(g_cls)
    extra = [k for k in actor_sd if not (k.startswith("mlp.") or k.startswith("distribution."))]
    norm = [k for k in extra if "normalizer" in k]
    if actor.get("obs_normalization") or norm:
        raise ShipError("actor uses obs_normalization; the organiser loader drops the normaliser buffers, "
                        "so final.pt would run un-normalised. Retrain with obs_normalization: false.")
    if actor.get("rnn_type") or actor.get("cnn_cfg"):
        custom.append(f"{a_cls} (rnn_type={actor.get('rnn_type')}, cnn_cfg={bool(actor.get('cnn_cfg'))})")
    if custom or extra:
        raise ShipError("custom architecture " + (", ".join(custom) or "(extra actor keys)")
                        + " is not shippable as-is: " + port_hint(custom, extra))
    act = str(actor.get("activation") or "elu").lower()
    if act != "elu":
        raise ShipError(f"actor activation is {act!r}; the organiser eval only reads the activation from "
                        "params/agent.yaml next to the checkpoint, not submission/agent.yaml, and falls back "
                        "to elu, so submission/final.pt would run with the wrong nonlinearity")
    return {"actor_class": a_cls, "algorithm_class": g_cls, "activation": act,
            "hidden_dims": [int(h) for h in actor.get("hidden_dims") or []]}


_ACTS = {"elu": "ELU", "relu": "ReLU", "tanh": "Tanh", "selu": "SELU", "gelu": "GELU", "silu": "SiLU",
         "sigmoid": "Sigmoid", "lrelu": "LeakyReLU", "softsign": "Softsign"}


def organiser_actor(actor_sd: dict, activation: str):
    """Rebuild the actor exactly like the organiser's ``_build_torch_policy`` and load it strictly."""
    import torch.nn as nn
    idx = mlp_layers(actor_sd)
    layers: list = []
    for n, i in enumerate(idx):
        w = actor_sd[f"mlp.{i}.weight"]
        layers.append(nn.Linear(int(w.shape[1]), int(w.shape[0])))
        if n < len(idx) - 1:
            layers.append(getattr(nn, _ACTS[activation])())
    seq = nn.Sequential(*layers)
    if [i for i, m in enumerate(seq) if isinstance(m, nn.Linear)] != idx:
        raise ShipError(f"mlp layer indices {idx} do not match a flat Linear/activation stack")
    sd = {k[len("mlp."):]: v for k, v in actor_sd.items() if k.startswith("mlp.")}
    try:
        seq.load_state_dict(sd, strict=True)
    except RuntimeError as e:
        raise ShipError(f"organiser-style actor rebuild failed to strict-load: {e}") from e
    return seq.eval()


def check_dims(actor_sd: dict, arch: dict, obs_dim: int) -> dict:
    idx = mlp_layers(actor_sd)
    shapes = [tuple(actor_sd[f"mlp.{i}.weight"].shape) for i in idx]
    hidden = [s[0] for s in shapes[:-1]]
    if arch["hidden_dims"] and hidden != arch["hidden_dims"]:
        raise ShipError(f"checkpoint hidden dims {hidden} != agent.yaml actor.hidden_dims {arch['hidden_dims']}")
    if shapes[0][1] != obs_dim:
        raise ShipError(f"checkpoint actor input {shapes[0][1]} != deploy.yaml obs dim {obs_dim}")
    if shapes[-1][0] != ACTION_DIM:
        raise ShipError(f"checkpoint actor output {shapes[-1][0]} != {ACTION_DIM}")
    return {"obs_dim": obs_dim, "hidden_dims": hidden, "action_dim": ACTION_DIM}


def rsl_rl_strict_load(agent: dict, actor_sd: dict, obs_dim: int) -> str:
    """Build the actor the organiser's trainer does (rsl_rl MLPModel from agent.yaml) and strict-load.
    Returns 'ok' or 'skipped: <why>'; raises ShipError on a load failure."""
    try:
        import torch
        from rsl_rl.models import MLPModel
        from tensordict import TensorDict
    except Exception as e:  # noqa: BLE001
        return f"skipped: rsl_rl not importable ({type(e).__name__})"
    a = agent.get("actor") or {}
    obs = TensorDict({"actor": torch.zeros(1, obs_dim)}, batch_size=[1])
    try:
        m = MLPModel(obs, {"actor": ["actor"]}, "actor", ACTION_DIM,
                     hidden_dims=tuple(a.get("hidden_dims") or ()), activation=a.get("activation", "elu"),
                     obs_normalization=bool(a.get("obs_normalization")),
                     distribution_cfg=copy.deepcopy(a.get("distribution_cfg")))
    except Exception as e:  # noqa: BLE001 - rsl_rl API drift: report, do not guess
        return f"skipped: MLPModel(...) from agent.yaml failed ({e})"
    try:
        m.load_state_dict(actor_sd, strict=True)
    except RuntimeError as e:
        raise ShipError(f"agent.yaml actor does not strict-load into rsl_rl MLPModel: {e}") from e
    return "ok"


def check_policy_match(seq, actor_sd: dict, policy: Path, obs_dim: int) -> dict:
    """final.pt (checkpoint) == the TorchScript policy that was evaluated: weights and outputs."""
    import torch
    try:
        ts = torch.jit.load(str(policy), map_location="cpu").eval()
    except Exception as e:  # noqa: BLE001
        raise ShipError(f"cannot load the evaluated TorchScript {policy}: {e}") from e
    tsd = ts.state_dict()
    werr = 0.0
    for k, v in actor_sd.items():
        if not k.startswith("mlp."):
            continue
        cand = [q for q in tsd if q == k or q.endswith("." + k)]
        if not cand:
            raise ShipError(f"TorchScript policy has no {k}; checkpoint and policy are different models")
        t = tsd[cand[0]]
        if tuple(t.shape) != tuple(v.shape):
            raise ShipError(f"{k}: checkpoint {tuple(v.shape)} vs TorchScript {tuple(t.shape)}")
        werr = max(werr, float((t.float() - v.float()).abs().max()))
    if werr > WEIGHT_TOL:
        raise ShipError(f"checkpoint actor weights differ from the evaluated TorchScript policy (max {werr:.2e}); "
                        "final.pt is not the iteration that was exported/evaluated")
    g = torch.Generator().manual_seed(0)
    xs = [torch.zeros(1, obs_dim), torch.randn(4, obs_dim, generator=g)]
    ferr = 0.0
    with torch.no_grad():
        for x in xs:
            a, b = seq(x), ts(x)
            if a.shape[-1] != ACTION_DIM or not bool(torch.isfinite(a).all()):
                raise ShipError(f"forward on the organiser rebuild gave shape {tuple(a.shape)} / non-finite values")
            ferr = max(ferr, float((a - b).abs().max()))
    if ferr > FORWARD_TOL:
        raise ShipError(f"organiser rebuild vs TorchScript forward differ by {ferr:.2e} "
                        "(normaliser or different activation in the exported policy?)")
    zero = seq(torch.zeros(1, obs_dim)).detach()
    return {"weights_max_abs_err": werr, "forward_max_abs_err": ferr,
            "zero_obs_action_finite": True, "zero_obs_action_abs_max": float(zero.abs().max())}


def check_joints(dep: dict) -> None:
    if dep.get("schema_version") != 2:
        raise ShipError(f"deploy.yaml schema_version {dep.get('schema_version')!r}, expected 2")
    for key in ("joint_names", "action_joint_order"):
        got = list(dep.get(key) or [])
        if key == "action_joint_order" and not got:
            continue
        if got != ORG_JOINTS:
            raise ShipError(f"deploy.yaml {key} is not the 16 organiser joints in order "
                            f"FL, FR, RL, RR x hip, thigh, calf, wheel: {got}")


def deploy_obs_dim(dep: dict) -> int:
    n1, h = dep.get("num_one_step_obs"), dep.get("history_size")
    if not n1 or not h:
        raise ShipError("deploy.yaml lacks num_one_step_obs / history_size")
    return int(n1) * int(h)


def trained_limits(env: dict) -> tuple[dict, str]:
    """Velocity box the policy actually trained on: the speed curriculum's ceiling (x_max, y_cap,
    yaw_cap; the curriculum widens lin_vel_x to (-cap, cap)) else the env's command ranges."""
    sp = (((env.get("curriculum") or {}).get("speed_levels") or {}).get("params") or {})
    rng = ((((env.get("commands") or {}).get("twist") or {}).get("ranges")) or {})

    def box(cap, fallback):
        if cap is not None:
            return [-abs(float(cap)), abs(float(cap))]
        if fallback:
            return [float(fallback[0]), float(fallback[1])]
        return None
    lim = {"lin_vel_x": box(sp.get("x_max"), rng.get("lin_vel_x")),
           "lin_vel_y": box(sp.get("y_cap"), rng.get("lin_vel_y")),
           "ang_vel_z": box(sp.get("yaw_cap"), rng.get("ang_vel_z"))}
    src = "env.yaml curriculum.speed_levels" if sp else "env.yaml commands.twist.ranges"
    if any(v is None for v in lim.values()):
        raise ShipError(f"cannot derive the trained velocity limits from env.yaml ({lim})")
    return lim, src


def check_velocity(dep: dict, trained: dict, eval_lim: dict | None, fix: bool) -> tuple[dict, list[str], bool]:
    tw = dep.get("twist_command") or {}
    warn: list[str] = []
    bad = {k: (tw.get(k), v) for k, v in trained.items()
           if tw.get(k) is None or any(abs(float(a) - float(b)) > VEL_TOL for a, b in zip(tw[k], v))}
    fixed = False
    if bad:
        msg = "; ".join(f"{k} deploy {d} vs trained {t}" for k, (d, t) in bad.items())
        if not fix:
            raise ShipError(f"deploy.yaml twist_command is not what the policy trained against: {msg}. "
                            "The runner writes it at start-up, before the speed curriculum widens the "
                            "range. Re-run with --fix-velocity to set twist_command to the trained limits.")
        dep["twist_command"] = {**tw, **{k: list(v) for k, v in trained.items()}}
        fixed = True
        warn.append(f"--fix-velocity: twist_command rewritten to the trained limits ({msg})")
    if eval_lim:
        ev = {"lin_vel_x": eval_lim.get("vx_max"), "lin_vel_y": eval_lim.get("vy_max"),
              "ang_vel_z": eval_lim.get("wz_max")}
        for k, cap in ev.items():
            if cap is not None and abs(abs(float(cap)) - max(abs(x) for x in trained[k])) > VEL_TOL:
                warn.append(f"eval command limit {k} {cap} != trained {trained[k]} (the Evaluation scores were "
                            "measured with the eval limits)")
    return dep, warn, fixed


# ---------------------------------------------------------------- model card
def _f(v, nd=3):
    if v is None:
        return "not recorded"
    if isinstance(v, float):
        return f"{v:.{nd}f}".rstrip("0").rstrip(".") if math.isfinite(v) else str(v)
    return str(v)


def model_card(m: dict) -> str:
    a, alg = m["agent"], (m["agent"].get("algorithm") or {})
    act = a.get("actor") or {}
    dep, summ, res = m["deploy"], m["summary"], m["results"] or {}
    stack = summ.get("stack") or {}
    agg = res.get("aggregate") or {}
    doms = ((res.get("selection") or {}).get("domains") or {}).get("scores") or agg.get("domains") or {}
    sp = m["speed"]
    obs_terms = [o.get("name") for o in dep.get("observations") or [] if isinstance(o, dict)]
    flags = (summ.get("health") or {}).get("flags") or []
    L = [f"# Model card — {m['exp']} / {m['run_id']}", "",
         f"Shipped by xfarm {__version__} from run `{m['exp']}/{m['run_id']}`, checkpoint iteration "
         f"{m['iteration']}.", "", "## Overview", "",
         f"- **Task:** `{m['task_id'] or 'not recorded'}`",
         "- **Robot:** wheeled quadruped, 16 DoF: 12 leg joints (FL/FR/RL/RR × hip/thigh/calf) + 4 wheels",
         f"- **Algorithm:** rsl_rl {alg.get('class_name', 'PPO')} (rsl-rl-lib {stack.get('rsl-rl-lib', 'not recorded')}) "
         f"via `{a.get('class_name', 'OnPolicyRunner')}`; actor MLP `{list(act.get('hidden_dims') or [])}`, "
         f"{str(act.get('activation', 'elu')).upper()}, {alg.get('schedule', '?')} LR schedule",
         f"- **Control:** {_f(1.0 / float(dep['policy_dt'])) if dep.get('policy_dt') else 'not recorded'} Hz "
         f"(policy_dt {dep.get('policy_dt')}, decimation {dep.get('decimation')}).",
         "", "## Interfaces", "",
         f"**Actor observation — {m['dims']['obs_dim']} dims.** {dep.get('history_size')} frames × "
         f"{dep.get('num_one_step_obs')} per frame, layout `{dep.get('history_layout')}`. Terms per frame, in order: "
         + ", ".join(f"`{t}`" for t in obs_terms) + ".", "",
         f"**Action — {ACTION_DIM} dims**, order FL, FR, RL, RR; per leg hip, thigh, calf, wheel "
         "(`deploy.yaml` `action_joint_order`).", "",
         "The authoritative machine-readable contract is `deploy.yaml` (schema v2).", "",
         f"**Velocity command limits (trained):** vx {sp['lin_vel_x']}, vy {sp['lin_vel_y']}, wz {sp['ang_vel_z']} "
         f"(from {m['speed_src']}).", "",
         "## Training", "",
         f"- **Command:** xfarm experiment `{m['exp']}`, job `{m['run_id']}`, xfarm commit `{m['commit'] or 'not recorded'}`",
         f"- **Iterations:** {summ.get('iterations')} of {summ.get('planned_iterations')} planned"
         + (f" (stopped early: {summ.get('stop_reason') or 'yes'})" if summ.get("stopped_early") else ""),
         f"- **num_envs:** {summ.get('num_envs')} · **seed:** {a.get('seed')} · **num_steps_per_env:** "
         f"{a.get('num_steps_per_env')} · **LR:** {alg.get('learning_rate')} ({alg.get('schedule')}, desired_kl "
         f"{alg.get('desired_kl')}) · **epochs:** {alg.get('num_learning_epochs')} · **minibatches:** "
         f"{alg.get('num_mini_batches')} · **γ** {alg.get('gamma')} · **λ** {alg.get('lam')} · **entropy** "
         f"{alg.get('entropy_coef')} · **clip** {alg.get('clip_param')}",
         "- **Curriculum:** " + (", ".join(m["curricula"]) or "none recorded")
         + (f"; speed levels {m['speed_params']}" if m["speed_params"] else ""),
         "- **Stack:** " + (", ".join(f"{k} {v}" for k, v in stack.items() if k != "gpu") or "not recorded"),
         f"- **Hardware:** {stack.get('gpu') or (('device ' + str(summ['device']) + ' (model not recorded)') if summ.get('device') else 'not recorded')}",
         f"- **Wall clock:** {_f(summ.get('train_seconds'), 1)} s of training",
         "", "## Artifacts", "", "| File | Purpose | SHA256 |", "|---|---|---|",
         f"| `final.pt` | TorchScript policy, iteration {m['iteration']} | `{m['sha']['final.pt']}` |",
         f"| `final_weights.pt` | raw checkpoint, weights only | `{m['sha']['final_weights.pt']}` |",
         f"| `deploy.yaml` | action/observation/gain contract (schema v2) | `{m['sha']['deploy.yaml']}` |",
         f"| `agent.yaml` | runner config, incl. the activation function | `{m['sha']['agent.yaml']}` |",
         "", "## Evaluation", ""]
    if res:
        L += [f"xfarm envsuite {res.get('suite_version')} (envsuite {res.get('envsuite_version')}), seed "
              f"{res.get('seed')}, {res.get('episodes')} episode(s) per point, {agg.get('scenarios_run')} scenarios.", "",
              f"- **Score:** {agg.get('score')} · falls {agg.get('falls')} · mean RMSE vx {agg.get('mean_rmse_vx')} · "
              f"mean CoT {agg.get('mean_cot')}", "",
              "| Domain | Subscore |", "|---|---|"] + [f"| {k} | {v} |" for k, v in doms.items()]
    else:
        L += ["Not evaluated on the current suite (shipped with --force)."]
    L += ["", "## Known limitations", "",
          "> **TODO (team):** review and complete this section before submitting. Facts recorded by xfarm:", ""]
    lim = []
    if summ.get("stopped_early"):
        lim.append(f"Stopped at {summ.get('iterations')} of {summ.get('planned_iterations')} planned iterations.")
    for f in flags:
        lim.append(f"Training health: {f.get('metric')}={f.get('value')}: {f.get('message')}")
    for k, v in sorted(doms.items(), key=lambda kv: kv[1] if isinstance(kv[1], (int, float)) else 1)[:3]:
        lim.append(f"Lowest domain subscores include {k} = {v}.")
    for w in m["warnings"]:
        lim.append(w)
    rnd = summ.get("randomisation") or {}
    na = [k for k, v in rnd.items() if v == "not-applied"]
    if na:
        lim.append("Domain randomisation not applied in training: " + ", ".join(na) + ".")
    lim.append("Not hardware-validated. Simulation only.")
    L += [f"- {x}" for x in lim]
    L += ["", "## Reproducing", "", "```bash", "scripts/eval_hs_dhav1w.sh submission/final.pt", "```", "",
          f"In xfarm: `xfarm ship {m['exp']}/{m['run_id']}` rebuilds this folder.", "",
          "## Provenance", "",
          f"Trained and evaluated with xfarm (commit `{m['commit'] or 'not recorded'}`), envsuite "
          f"{res.get('envsuite_version', 'not recorded')}. Robot description: the organiser's assets (not "
          "included here).", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- dark repo
def _git(*args, cwd: Path, check=True) -> str:
    p = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, encoding="utf-8")
    if check and p.returncode != 0:
        raise ShipError(f"git {' '.join(args)} in {cwd} failed: {(p.stderr or '').strip()}")
    return (p.stdout or "").strip()


def clean_copy(dark: Path, dest: Path) -> str:
    """Committed tree of ``dark`` (git archive, so local edits never leak in), else a plain copy."""
    if shutil.which("git") and (dark / ".git").exists():
        z = dest.parent / "dark.zip"
        _git("archive", "--format=zip", "-o", str(z), "HEAD", cwd=dark)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)
        z.unlink()
        return "git archive HEAD"
    shutil.copytree(dark, dest, ignore=shutil.ignore_patterns(".git"))
    return "copy (not a git checkout)"


def dark_eval(dark: Path, sub: Path, timeout_s: float = EVAL_TIMEOUT_S, run=subprocess.run) -> dict:
    from .osutil import shell_script_argv
    script = dark / "scripts" / "eval_hs_dhav1w.sh"
    if not script.is_file():
        return {"status": "skipped", "note": f"{script} not found"}
    with tempfile.TemporaryDirectory(prefix="xfarm-ship-") as td:
        work = Path(td) / "dark"
        how = clean_copy(dark, work)
        tgt = work / "submission"
        if tgt.exists():
            shutil.rmtree(tgt)
        shutil.copytree(sub, tgt)
        argv = shell_script_argv(work / "scripts" / "eval_hs_dhav1w.sh", "submission/final.pt")
        if argv is None:
            return {"status": "skipped", "note": "no bash on PATH; run scripts/eval_hs_dhav1w.sh submission/final.pt by hand"}
        try:
            p = run(argv, cwd=str(work), capture_output=True, text=True, encoding="utf-8",
                    errors="replace", timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "note": f"no result within {timeout_s:g} s", "copy": how}
        except OSError as e:
            return {"status": "skipped", "note": f"could not start: {e}"}
        tail = "\n".join(((p.stdout or "") + (p.stderr or "")).splitlines()[-15:])
        return {"status": "ok" if p.returncode == 0 else "failed", "exit_code": p.returncode,
                "copy": how, "tail": tail}


def into_dark(dark: Path, sub: Path, run_id: str, force: bool = False) -> dict:
    if not (dark / ".git").exists():
        raise ShipError(f"--into-dark: {dark} is not a git checkout")
    if _git("status", "--porcelain", "--", "submission", cwd=dark):
        raise ShipError(f"--into-dark: {dark}/submission has uncommitted changes; commit or stash them first")
    branch = f"submission/{run_id}"
    exists = bool(_git("branch", "--list", branch, cwd=dark))
    if exists and not force:
        raise ShipError(f"--into-dark: branch {branch} already exists (use --force to replace it)")
    _git("checkout", "-q", "-B" if exists else "-b", branch, cwd=dark)
    tgt = dark / "submission"
    tgt.mkdir(exist_ok=True)
    for name in SUBMISSION_FILES:
        shutil.copy2(sub / name, tgt / name)
    _git("add", "--", "submission", cwd=dark)
    _git("-c", "user.name=xfarm dev", "-c", "user.email=dev@xfarm.invalid", "commit", "-q", "-m",
         f"submission: {run_id}", "--", "submission", cwd=dark)
    return {"branch": branch, "commit": _git("rev-parse", "HEAD", cwd=dark), "pushed": False}


# ---------------------------------------------------------------- main
def ship(cfg, ref: str, out: Path | None = None, dark: Path | None = None, into: bool = False,
         force: bool = False, no_check: bool = False, fix_velocity: bool = False, fetch=None,
         eval_timeout_s: float = EVAL_TIMEOUT_S, log=print) -> dict:
    if into and not dark:
        raise ShipError("--into-dark needs --dark PATH")
    run = resolve_run(cfg, ref, fetch=fetch)
    files = run_files(run)
    job = _json(run / "job_result.json")
    exp, run_id = run.parent.name, run.name
    warnings: list[str] = []

    # --- same run, same iteration, the evaluated policy
    for k in ("checkpoint", "deploy", "agent", "policy"):
        if run.resolve() not in Path(files[k]).resolve().parents:
            raise ShipError(f"{k} {files[k]} is not inside run {run}")
    it = files["iteration"]
    if it is None or _iter_of(files["checkpoint"]) != it:
        raise ShipError(f"checkpoint {files['checkpoint'].name} is not the exported iteration {it}")
    pol_sha = sha256(files["policy"])
    suite = current_suite(cfg)
    res, res_path = pick_results(run, suite, pol_sha)
    if not res:
        if not force:
            raise ShipError(f"{run_id} has no eval results; run `xfarm eval` first (or --force)")
        warnings.append("not evaluated (shipped with --force)")
    else:
        if res.get("suite_version") != suite:
            if not force:
                raise ShipError(f"{run_id} was evaluated on {res.get('suite_version')}, current suite is {suite}; "
                                f"re-evaluate it (`xfarm eval`) or pass --force")
            warnings.append(f"evaluated on {res.get('suite_version')}, not the current {suite} (--force)")
        rsha = (res.get("policy") or {}).get("sha256")
        if rsha and rsha != pol_sha:
            raise ShipError(f"{res_path} evaluated policy sha {rsha[:12]}…, run's policy/final.pt is {pol_sha[:12]}…")
    agent_txt = files["agent"].read_bytes()
    pa = run / "policy" / "agent.yaml"
    if pa.is_file() and pa.read_bytes() != agent_txt:
        raise ShipError("train/params/agent.yaml differs from policy/agent.yaml (files from different runs?)")
    agent, dep = load_yaml(files["agent"]), load_yaml(files["deploy"])
    pd = run / "policy" / "deploy.yaml"
    if pd.is_file():
        pdep = load_yaml(pd)
        for key in ("joint_names", "actions", "observations", "default_joint_pos", "num_one_step_obs", "history_size"):
            if pdep.get(key) != dep.get(key):
                raise ShipError(f"train/params/deploy.yaml and the evaluated policy/deploy.yaml differ in {key!r}")
    env = load_yaml(files["env"]) if files["env"].is_file() else {}

    # --- weights / architecture
    ck = _load_ckpt(files["checkpoint"])
    actor_sd = ck["actor_state_dict"]
    if isinstance(ck.get("iter"), int) and ck["iter"] != it:
        warnings.append(f"checkpoint stores iter {ck['iter']} (file name / summary say {it})")
    check_finite(actor_sd)
    arch = check_architecture(agent, actor_sd)
    check_joints(dep)
    obs_dim = deploy_obs_dim(dep)
    dims = check_dims(actor_sd, arch, obs_dim)
    seq = organiser_actor(actor_sd, arch["activation"])
    rsl = rsl_rl_strict_load(agent, actor_sd, obs_dim)
    if rsl != "ok":
        warnings.append(f"rsl_rl MLPModel strict load {rsl}")
    match = check_policy_match(seq, actor_sd, files["policy"], obs_dim)

    # --- velocity limits
    trained, speed_src = trained_limits(env) if env else (None, "")
    if trained is None:
        raise ShipError("no train/params/env.yaml: cannot confirm the trained velocity limits")
    eval_lim = (res.get("suite_config") or {}).get("command_limits") if res else None
    dep, vwarn, vfixed = check_velocity(dep, trained, eval_lim, fix_velocity)
    warnings += vwarn

    # --- write
    out = Path(out) if out else cfg.root / "ship"
    dest = out / f"{exp}__{run_id}"
    sub = dest / "submission"
    if sub.exists():
        if not force:
            raise ShipError(f"{sub} exists (use --force to overwrite)")
        shutil.rmtree(sub)
    sub.mkdir(parents=True)
    # dark's contract: final.pt is TorchScript, the policy that was evaluated; final_weights.pt is the raw checkpoint.
    shutil.copyfile(files["policy"], sub / "final.pt")
    shutil.copyfile(files["checkpoint"], sub / "final_weights.pt")
    if vfixed:
        (sub / "deploy.yaml").write_text(yaml.safe_dump(dep, sort_keys=False), encoding="utf-8")
    else:
        shutil.copyfile(files["deploy"], sub / "deploy.yaml")
    shutil.copyfile(files["agent"], sub / "agent.yaml")
    if sha256(sub / "final.pt") != sha256(files["policy"]) or sha256(sub / "final_weights.pt") != sha256(files["checkpoint"]):
        raise ShipError("the copied files do not match the run's policy and checkpoint")
    sp = (((env.get("curriculum") or {}).get("speed_levels") or {}).get("params") or {})
    meta = {"agent": agent, "deploy": dep, "summary": files["summary"], "results": res, "exp": exp,
            "run_id": run_id, "iteration": it, "dims": dims, "speed": trained, "speed_src": speed_src,
            "speed_params": {k: sp[k] for k in ("x_min", "x_max", "y_cap", "yaw_cap", "step_up", "step_down") if k in sp},
            "curricula": sorted((env.get("curriculum") or {}).keys()),
            "task_id": files["summary"].get("task_id") or _cfg_task(cfg), "commit": job.get("commit"),
            "warnings": warnings, "sha": {n: sha256(sub / n) for n in ("final.pt", "final_weights.pt", "deploy.yaml", "agent.yaml")}}
    card = model_card(meta)
    for h in CARD_HEADINGS:
        assert h in card, h
    (sub / "MODEL_CARD.md").write_text(card, encoding="utf-8")

    checks = {"same_run": "ok", "suite": res.get("suite_version") if res else None, "finite": "ok",
              "joints": "ok", "architecture": arch, "dims": dims, "organiser_rebuild": "ok",
              "rsl_rl_strict_load": rsl, "policy_match": match, "velocity": "fixed" if vfixed else "ok",
              "trained_limits": trained, "eval_limits": eval_lim}
    dark_res = None
    if dark and not no_check:
        dark_res = dark_eval(Path(dark), sub, eval_timeout_s)
        log(f"[xfarm] organiser eval in a clean copy: {dark_res['status']} {dark_res.get('note', '')}")
    elif not dark:
        dark_res = {"status": "skipped", "note": "no --dark PATH given"}
    else:
        dark_res = {"status": "skipped", "note": "--no-check"}
    checks["organiser_eval"] = dark_res
    into_res = into_dark(Path(dark), sub, run_id, force=force) if into else None

    manifest = {"schema": 1, "created_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "run": f"{exp}/{run_id}", "run_id": run_id, "experiment": exp, "iteration": it,
                "suite": res.get("suite_version") if res else None,
                "score": (res.get("aggregate") or {}).get("score") if res else None,
                "files": {n: sha256(sub / n) for n in SUBMISSION_FILES},
                "source": {"checkpoint": files["checkpoint"].relative_to(run).as_posix(),
                           "deploy": files["deploy"].relative_to(run).as_posix(),
                           "agent": files["agent"].relative_to(run).as_posix(),
                           "evaluated_policy_sha256": pol_sha,
                           "results": res_path.relative_to(run).as_posix() if res_path else None},
                "xfarm_commit": job.get("commit"), "xfarm_version": __version__,
                "xfarm_ship_commit": _head(cfg.root),
                "envsuite_version": (res or {}).get("envsuite_version") or job.get("envsuite_version"),
                "envsuite_commit": (res or {}).get("envsuite_commit") or job.get("envsuite_commit"),
                "envsuite_manifest_sha256": (res or {}).get("manifest_sha256"),
                "velocity_fixed": vfixed, "forced": bool(force), "warnings": warnings, "checks": checks,
                "into_dark": into_res}
    (dest / "SHIP.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return {"dest": dest, "submission": sub, "manifest": manifest}


def _cfg_task(cfg) -> str | None:
    from .config import is_placeholder
    try:
        t = cfg["train"].get("task_id")
    except Exception:  # noqa: BLE001
        return None
    return None if not t or is_placeholder(t) else t


def _head(repo: Path) -> str | None:
    try:
        return _git("rev-parse", "HEAD", cwd=repo) or None
    except (ShipError, OSError):
        return None
