#!/usr/bin/env python3
"""Policy benchmark: runs the same realistic-conditions suite (configs/bench.yaml) on ANY policy with the deploy.yaml interface
(360 observations -> 16 actions) and writes a scorecard. Resumable: a finished job leaves a DONE file and is skipped.

  # laptop, MuJoCo reference (fast, parallel):
  python scripts/bench.py --policy assets/policies/new/final.pt --name new --backend mujoco --workers 8
  # on the Vast instance, Isaac Sim (physics under test):
  bash vast/bench.sh assets/policies/new/final.pt new
  python scripts/bench.py --policy P --name N --backend mujoco --plan      # only print the jobs and the time estimate

Stages: intake (no sim) -> realistic -> attribution -> sweep -> hardware -> report. Select with --stages.
Output: results/bench/<name>/<backend>/ (jobs/, intake.json, scorecard.md, scorecard.json). Nothing here changes the physics."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from core import benchmark, perturb  # noqa: E402
import factor_sweep  # noqa: E402

ALL_STAGES = ["intake", "realistic", "attribution", "sweep", "hardware", "report"]
SIM_S = {"factor_probe": 15.0, "dash_100m": 25.0}                  # simulated seconds per episode (rough, for --plan)
SEC_PER_SIM_S = {"mujoco": 0.8, "isaac": 4.5}                      # measured: MuJoCo 12 s per 15 s episode; Isaac 115 s per 26 s dash


class Job:
    def __init__(self, name, args, est_s, parallel_ok=True):
        self.name, self.args, self.est_s, self.parallel_ok = name, args, est_s, parallel_ok


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def policy_paths(policy):
    """--policy may be a policy folder (assets/policies/<name>/, from scripts/policy_add.py) or a bare .pt file (legacy robot.yaml)."""
    p = Path(policy)
    if p.is_dir():
        return p / "final.pt", p
    return p, None


def intake(policy, out: Path):
    """Interface and sanity checks that need no simulator. Fails loudly instead of benchmarking something that cannot run."""
    import numpy as np
    import torch
    pt, pdir = policy_paths(policy)
    policy = pt
    H = 6
    if pdir is not None:
        H = int(yaml.safe_load((pdir / "robot.yaml").read_text())["observation"]["history_size"])
    N = 60 * H
    la = 41 * H + 16 * (H - 1)                                       # newest last_action frame in the term-major history
    r = {"policy_file": str(Path(policy).resolve()), "sha256": sha256(policy), "bytes": Path(policy).stat().st_size, "checks": {}, "obs_len": N}
    m = torch.jit.load(str(policy), map_location="cpu")
    r["parameters"] = int(sum(p.numel() for p in m.parameters()))
    obs = torch.zeros(1, N)
    y = m(obs)
    r["checks"]["output_shape_is_1x16"] = tuple(y.shape) == (1, 16)
    rng = np.random.default_rng(0)
    seq = [torch.tensor(rng.normal(0, 0.3, (1, N)), dtype=torch.float32) for _ in range(60)]
    for s in seq: s[:, la:la + 16] = 0.1                                # last action nonzero: stays in the same episode
    def run():
        m(torch.zeros(1, N))                                       # all-zero last action = state reset (deploy.yaml)
        return [m(s).detach().numpy().copy() for s in seq]
    def fresh_run():
        mm = torch.jit.load(str(policy), map_location="cpu")
        return [mm(s).detach().numpy().copy() for s in seq]
    a, b = fresh_run(), fresh_run()
    r["checks"]["deterministic_from_fresh_load"] = all(np.array_equal(x, y_) for x, y_ in zip(a, b))
    c, d_ = run(), run()                                              # the documented in-place reset (zero last-action frame)
    r["documented_zero_reset_repeatable"] = all(np.array_equal(x, y_) for x, y_ in zip(c, d_))      # two rollouts, each preceded by the zero-last-action reset
    r["documented_zero_reset_equals_fresh_load"] = all(np.array_equal(x, y_) for x, y_ in zip(a, c))
    r["note"] = "the benchmark starts every episode from a freshly loaded policy, so a policy whose in-place reset is incomplete cannot leak state between episodes"
    r["checks"]["outputs_finite"] = all(np.isfinite(x).all() for x in a)
    r["max_abs_action"] = float(max(np.abs(x).max() for x in a))
    ref = (ROOT / "assets/deploy.yaml").read_text()
    r["deploy_yaml_used"] = "assets/deploy.yaml"
    r["deploy_yaml_sha256"] = hashlib.sha256(ref.encode()).hexdigest()
    r["ok"] = all(r["checks"].values())
    (out / "intake.json").write_text(json.dumps(r, indent=1))
    return r


def build_jobs(stage, a, cfg, out: Path, backend: str):
    be = backend
    py = sys.executable if be == "mujoco" else "/isaac-sim/python.sh"
    pt, pdir = policy_paths(a.policy)
    base = [py, str(ROOT / "scripts/run_policy.py"), "--backend", be] + (["--policy-dir", str(pdir.resolve())] if pdir else ["--policy", str(pt.resolve())])
    envs = cfg["environments"]
    jobs = []
    if stage == "realistic":
        rc = cfg["realistic"]
        ns, ds = rc["nominal_seeds"][be], rc["dash_seeds"][be]
        chunk = 1 if (be == "mujoco" or a.workers > 1) else 10_000   # Isaac with one worker: one process (app start-up paid once); with several: one seed per process
        for env in envs:
            e = ["--env", env]
            jobs.append(Job(f"realistic/{env}/ideal_probe", base + e + ["--scenarios", ",".join(rc["scenarios"]), "--profiles", "ideal", "--seeds", "1", "--no-steplogs"], 3 * SIM_S["factor_probe"]))
            for i in range(0, ns, chunk):
                n = min(chunk, ns - i)
                jobs.append(Job(f"realistic/{env}/nominal_probe_s{i}", base + e + ["--scenarios", ",".join(rc["scenarios"]), "--profiles", "nominal", "--seeds", str(n), "--first-seed", str(i), "--no-steplogs"], 3 * n * SIM_S["factor_probe"]))
            if rc.get("dash"):
                jobs.append(Job(f"realistic/{env}/ideal_dash", base + e + ["--scenarios", "dash_100m", "--profiles", "ideal", "--seeds", "1", "--no-steplogs"], SIM_S["dash_100m"]))
                for i in range(0, ds, chunk):
                    n = min(chunk, ds - i)
                    extra = ["--probe-q"] if (be == "isaac" and i == 0) else []
                    jobs.append(Job(f"realistic/{env}/nominal_dash_s{i}", base + e + ["--scenarios", "dash_100m", "--profiles", "nominal", "--seeds", str(n), "--first-seed", str(i)] + extra, n * SIM_S["dash_100m"]))
    elif stage == "attribution" and cfg["attribution"]["enabled"]:
        rows = benchmark.load_rows(out / "jobs")
        profs = "|".join(["nomdrop:"] + [f"nomdrop:{g}" for g in perturb.GROUPS] + [f"nomonly:{g}" for g in perturb.GROUPS])
        for env in envs:
            fails = sorted([r for r in rows if r["profile"] == "nominal" and r["fell"] and r["_job"].startswith(f"realistic/{env}/")],
                           key=lambda r: (r["seed"], r["label"]))[: cfg["attribution"]["max_failures"]]
            for r in fails:
                jobs.append(Job(f"attribution/{env}/{r['scenario']}_{r['label']}_s{r['seed']}",
                                base + ["--env", env, "--scenarios", r["scenario"], "--labels", r["label"], "--profiles", profs, "--seeds", "1",
                                        "--first-seed", str(r["seed"]), "--no-steplogs"], 41 * SIM_S.get(r["scenario"], 15.0)))
    elif stage == "sweep" and cfg["sweep"]["enabled"]:
        keys = cfg["sweep"]["keys"]
        keys = list(factor_sweep.FACTORS) if keys == "all" else keys
        if be == "isaac" and a.sweep_keys:
            keys = a.sweep_keys.split(",")
        step = 4 if be == "mujoco" else len(keys)                   # MuJoCo: key groups run in parallel
        for env in envs:
            for i in range(0, len(keys), step):
                ks = keys[i:i + step]
                profs = ["ideal"] + [f"one:{k}={v}" for k in ks for v in factor_sweep.FACTORS[k][0]]
                jobs.append(Job(f"sweep/{env}/keys{i // step}", base + ["--env", env, "--scenarios", "factor_probe", "--profiles", "|".join(profs),
                                                                       "--seeds", str(cfg["sweep"]["seeds"]), "--no-steplogs"],
                                len(profs) * 3 * SIM_S["factor_probe"]))
    return jobs


def run_job(job: Job, out: Path):
    d = out / "jobs" / job.name
    if (d / "DONE").exists():
        return job.name, "skipped (done)", 0.0
    d.mkdir(parents=True, exist_ok=True)
    log = d / "run.log"
    t0 = time.time()
    env = None
    import os
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", ACCEPT_EULA="Y", PRIVACY_CONSENT="Y", OMNI_KIT_ACCEPT_EULA="YES")
    with open(log, "w") as lf:
        rc = subprocess.call(job.args + ["--out", str(d)], stdout=lf, stderr=subprocess.STDOUT, env=env)
    if rc == 0:
        (d / "DONE").write_text(f"{time.time() - t0:.0f} s\n")
    return job.name, f"exit {rc}", time.time() - t0


def run_stage(stage, a, cfg, out, backend):
    jobs = build_jobs(stage, a, cfg, out, backend)
    est = sum(j.est_s for j in jobs) * SEC_PER_SIM_S[backend]
    print(f"[{stage}] {len(jobs)} jobs, ~{est / 60:.0f} min of single-process work (/{a.workers} workers)", flush=True)
    if a.plan:
        return True
    ok = True
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for name, status, secs in ex.map(lambda j: run_job(j, out), jobs):
            print(f"  {name}: {status} ({secs:.0f}s)", flush=True)
            ok &= status.startswith(("skipped", "exit 0"))
    return ok


def hardware(a, cfg, out, backend):
    """Self-contact distances and joint-limit use from the first nominal dash of each environment."""
    import self_contact_offline as sc
    res = {}
    for env in cfg["environments"]:
        d = out / "jobs" / "realistic" / env / "nominal_dash_s0"
        probe = sorted((d / "steplogs").glob("*__probe.npz"))
        logs = sorted(p for p in (d / "steplogs").glob("*.npz") if not p.name.endswith("__probe.npz"))
        src = probe[0] if probe else (logs[0] if logs else None)
        if src is None:
            res[env] = {"error": "no step log (dash job missing)"}
            continue
        import numpy as np
        t_fall = None
        if logs:
            L = np.load(logs[0])
            ff = np.where(np.asarray(L["fell_flag"]).astype(bool))[0] if "fell_flag" in L.files else []
            t_fall = float(L["t"][ff[0]]) if len(ff) else None
        r = sc.analyse(src, stride=5 if probe else 1, workers=a.workers, t_max=t_fall)
        r["source"] = "1 kHz probe from the physics engine" if probe else "50 Hz policy-step log"
        r["analysed_until_fall_s"] = t_fall
        res[env] = r
    (out / "hardware.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--backend", choices=("mujoco", "isaac"), default="mujoco")
    ap.add_argument("--suite", default=str(ROOT / "configs/bench.yaml"))
    ap.add_argument("--stages", default=",".join(ALL_STAGES))
    ap.add_argument("--workers", type=int, default=None, help="parallel jobs (default 6 for MuJoCo, 1 for Isaac)")
    ap.add_argument("--plan", action="store_true", help="print jobs and a time estimate, run nothing")
    ap.add_argument("--sweep-keys", default=None, help="comma-separated knobs (default: the suite's; use it to keep an Isaac sweep short)")
    a = ap.parse_args()
    a.workers = a.workers or (6 if a.backend == "mujoco" else 1)
    cfg = yaml.safe_load(open(a.suite))
    out = ROOT / "results" / "bench" / a.name / a.backend
    out.mkdir(parents=True, exist_ok=True)
    meta = {"name": a.name, "backend": a.backend, "policy": str(Path(a.policy).resolve()), "gains": "policy deploy.yaml" if Path(a.policy).is_dir() else "legacy constants (robot.yaml)", "sha256": sha256(policy_paths(a.policy)[0]),
            "suite": cfg, "started": time.ctime()}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    stages = a.stages.split(",")
    ok = True
    if "intake" in stages:
        r = intake(a.policy, out)
        print("[intake]", "OK" if r["ok"] else "FAILED", r["checks"], flush=True)
        if not r["ok"]:
            sys.exit("intake failed: the policy does not meet the interface; not simulating it")
    for st in ("realistic", "attribution", "sweep"):
        if st in stages:
            ok &= run_stage(st, a, cfg, out, a.backend)
    if "hardware" in stages and cfg["hardware"]["enabled"] and not a.plan:
        hardware(a, cfg, out, a.backend)
    if "report" in stages and not a.plan:
        import bench_report
        bench_report.write(out, cfg)
        print("scorecard:", out / "scorecard.md")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
