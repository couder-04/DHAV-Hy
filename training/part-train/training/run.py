"""Entry script: several warm-started PPO trainings at once, spread over the job's GPUs.

plan.json: {"iterations": 500, "num_envs": 4096, "gpus": [[["C0", 3], ["V1", 3]], [["S2", 3]]]}
Each inner list runs at the same time on one GPU. Each arm's settings are in arms/<arm>.json.
Kept in the output folder: each run's final checkpoint, a short progress log (iteration lines only),
versions and timings. The trainer's full output stays on the server.
"""
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path.cwd()
OUT = Path(os.environ.get("XFARM_OUT") or "out").resolve()
OUT.mkdir(parents=True, exist_ok=True)
CODE = HERE / "code"
PLAN = json.loads((HERE / "plan.json").read_text())
PKG = next(p.name for p in CODE.iterdir() if (p / "mjlab").is_dir())
REPORT = {"plan": PLAN, "runs": {}}


def say(*a):
    print("[node]", *a, flush=True)


def link_assets():
    """Link the server's robot model into the package (it is never shipped)."""
    src = next((Path(v) for k, v in os.environ.items() if k.endswith("_ASSETS_DIR") and Path(v).is_dir()), None)
    if src is None:
        raise SystemExit("no robot model folder on this server")
    dst = next(d for d in (CODE / PKG / "mjlab" / "assets").iterdir() if d.is_dir() and d.name != "__pycache__")
    for name in ("meshes", "urdf", "LICENSE"):
        if (src / name).exists() and not (dst / name).exists():
            os.symlink(src / name, dst / name)
    x = dst / "xmls"
    x.mkdir(exist_ok=True)
    robot = [f for f in (src / "xmls").iterdir() if f.suffix == ".xml" and not f.name.startswith("scene_")]
    if len(robot) != 1:
        raise SystemExit(f"expected one robot model file, found {len(robot)}")
    want = re.search(r'Path\(__file__\)\.parent / "xmls" / "([^"]+)"', next(dst.glob("*_constants.py")).read_text()).group(1)
    if not (x / want).exists():
        os.symlink(robot[0], x / want)
    REPORT["robot_model_sha1"] = hashlib.sha1(robot[0].read_bytes()).hexdigest()


def versions():
    code = ("import importlib.metadata as m\nfor p in ('mjlab','mujoco','mujoco-warp','warp-lang','rsl-rl-lib','torch'):\n"
            "  try: print(p, m.version(p))\n  except Exception as e: print(p, 'missing')\n"
            "import torch; print('gpus', torch.cuda.device_count(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')\n"
            "import rsl_rl.algorithms.ppo as P, inspect; print('symmetry', 'symmetry_cfg' in inspect.signature(P.PPO.__init__).parameters)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    REPORT["versions"] = r.stdout.strip().splitlines() + ([r.stderr.strip()[-300:]] if r.returncode else [])
    say("versions:", "; ".join(REPORT["versions"]))


def task_id():
    code = (f"import mjlab.tasks, {PKG}.mjlab.tasks\nfrom mjlab.tasks.registry import list_tasks\n"
            "h=[t for t in list_tasks() if '-Velocity-Launch-' in t and 'Play' not in t]\nassert len(h)==1, h\nprint(h[0])")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=CODE, env=dict(os.environ, PYTHONPATH=str(CODE)))
    if r.returncode:
        say("task lookup failed:", r.stderr.strip()[-500:])
        raise SystemExit(1)
    return r.stdout.strip().splitlines()[-1]


def main():
    link_assets()
    versions()
    task = task_id()
    visible = [g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if g != ""]
    (CODE / "logs").mkdir(exist_ok=True)
    (OUT / "progress").mkdir(exist_ok=True)
    procs = []
    for gi, runs in enumerate(PLAN["gpus"]):
        for arm, seed in runs:
            name = f"t18_{arm}s{seed}"
            env = dict(os.environ, PYTHONPATH=str(CODE), CUDA_VISIBLE_DEVICES=visible[gi % len(visible)],
                       PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                       **json.loads((HERE / "arms" / f"{arm}.json").read_text()))
            cmd = [sys.executable, "scripts/mjlab/train.py", "--task", task, "--num_envs", str(PLAN["num_envs"]),
                   "--device", "cuda:0", "--max_iterations", str(PLAN["iterations"]), "--experiment_name", "t18node",
                   "--run_name", name, "--logger", "tensorboard", "--headless", "--warm_start", str(HERE / "warm.pt"),
                   "--seed", str(seed)]
            log = open(CODE / "logs" / f"{name}.stdout.log", "w")
            procs.append((name, gi, subprocess.Popen(cmd, cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT), log))
            say(f"start {name} on gpu {gi} ({len(runs)} on that gpu)")
            time.sleep(20)          # stagger graph capture
    t0 = time.time()
    def snapshot():
        """Copy each run's newest checkpoint into the kept output, so a kill never loses everything."""
        for name, gi, p, _ in procs:
            run_dir = sorted(glob.glob(str(CODE / "logs" / "**" / f"*_{name}"), recursive=True))
            ck = sorted(glob.glob(run_dir[-1] + "/model_*.pt"), key=lambda s: int(re.search(r"model_(\d+)", s).group(1))) if run_dir else []
            if ck and ck[-1] != last.get(name):
                (OUT / "ckpt").mkdir(exist_ok=True)
                shutil.copyfile(ck[-1], OUT / "ckpt" / f"{name}_{Path(ck[-1]).name}")
                last[name] = ck[-1]
    last = {}
    while any(p.poll() is None for _, _, p, _ in procs):
        time.sleep(120)
        snapshot()
        for name, gi, p, _ in procs:
            its = re.findall(r"Learning iteration (\d+)/", (CODE / "logs" / f"{name}.stdout.log").read_text(errors="ignore"))
            say(f"{name}: {its[-1] if its else 0} its, {'running' if p.poll() is None else 'exit ' + str(p.returncode)}")
    for name, gi, p, log in procs:
        log.close()
        txt = (CODE / "logs" / f"{name}.stdout.log").read_text(errors="ignore")
        keep = [l for l in txt.splitlines() if re.search(r"(?i)learning iteration|iteration time|mean reward|mean episode length|traceback|error", l)]
        (OUT / "progress" / f"{name}.txt").write_text("\n".join(l.strip() for l in keep[-4000:]) + "\n")
        it_t = [float(x) for x in re.findall(r"Iteration time:\s*([\d.]+)s", txt)]
        run_dir = sorted(glob.glob(str(CODE / "logs" / "**" / f"*_{name}"), recursive=True))
        ck = sorted(glob.glob(run_dir[-1] + "/model_*.pt"), key=lambda s: int(re.search(r"model_(\d+)", s).group(1))) if run_dir else []
        if ck:
            (OUT / "ckpt").mkdir(exist_ok=True)
            shutil.copyfile(ck[-1], OUT / "ckpt" / f"{name}_{Path(ck[-1]).name}")
        if run_dir and (Path(run_dir[-1]) / "params").is_dir():
            p_dst = OUT / "params" / name
            shutil.copytree(Path(run_dir[-1]) / "params", p_dst, dirs_exist_ok=True)
        REPORT["runs"][name] = {"gpu": gi, "exit": p.returncode, "iterations": len(it_t),
                                "s_per_it_median": sorted(it_t)[len(it_t) // 2] if it_t else None,
                                "last_ckpt": Path(ck[-1]).name if ck else None}
        say(f"{name}: exit {p.returncode}, {len(it_t)} its, median {REPORT['runs'][name]['s_per_it_median']} s/it")
    REPORT["wall_s"] = round(time.time() - t0)
    (OUT / "node_report.json").write_text(json.dumps(REPORT, indent=1) + "\n")
    sys.exit(0 if all(p.returncode == 0 for _, _, p, _ in procs) else 1)


main()
