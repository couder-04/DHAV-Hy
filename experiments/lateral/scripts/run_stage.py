#!/usr/bin/env python3
"""Run one training stage from configs/<name>.json: phase 1 (PPO) -> phase 2 (adaptation) -> TorchScript export.

    python scripts/run_stage.py configs/c1_selfcoll.json [--phase1-ckpt-iter N] [--skip-phase1] [--gate]

Outputs: logs/him_rsl_rl/mjlab/rma4/rma9/<timestamp>_<name>/model_*.pt   (phase 1)
         stages/<name>[_it<N>]/final.pt + deploy.yaml ...               (phase 2, RMA checkpoint)
         stages/<name>[_it<N>]/export/final.pt                          (TorchScript, deployable)
"""
import argparse, glob, json, os, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = "xTerra-Mjlab-Velocity-RMA9-Dhav1w"
PY = sys.executable

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--phase1-ckpt-iter", type=int, default=None, help="use model_<N>.pt for phase 2 (default: last)")
ap.add_argument("--skip-phase1", action="store_true", help="reuse the newest existing phase-1 run of this name")
ap.add_argument("--warm", default=None, help="override the warm-start checkpoint from the config")
ap.add_argument("--gate", action="store_true", help="run scripts/gate_score.py on the exported policy")
a = ap.parse_args()

spec = json.loads(Path(a.config).read_text())
name = spec["name"]
env = dict(os.environ); env.update({k: str(v) for k, v in spec["env"].items()})


def run(cmd, **kw):
    cmd = [str(c) for c in cmd]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=kw.pop("env", env), check=True, **kw)


def run_dirs():
    return sorted(glob.glob(str(ROOT / f"logs/him_rsl_rl/mjlab/rma4/rma9/*_{name}")))


if not a.skip_phase1:
    run([PY, "scripts/train_rma9.py", "--task", TASK, "--num_envs", spec["envs1"], "--max_iterations", spec["iters1"],
         "--learning_rate", spec["lr"], "--entropy_coef", spec["ent"], "--logger", "tensorboard",
         "--run_name", name, "--warm_start", a.warm or spec["warm"]])
d = run_dirs()[-1]
ckpts = {int(re.search(r"model_(\d+)\.pt", p).group(1)): p for p in glob.glob(d + "/model_*.pt")}
it = a.phase1_ckpt_iter if a.phase1_ckpt_iter is not None else max(ckpts)
stage = ROOT / "stages" / (name if a.phase1_ckpt_iter is None else f"{name}_it{it}")
stage.mkdir(parents=True, exist_ok=True)
run([PY, "scripts/train_rma9_phase2.py", "--phase1", ckpts[it], "--task", TASK, "--iters", spec["iters2"],
     "--num-envs", spec["envs2"], "--out", stage])
(stage / "export").mkdir(exist_ok=True)
env2 = dict(env); env2["POLICY_DIR"] = str(stage)
run([PY, "scripts/export_rma_torchscript.py", stage / "export" / "final.pt", "--ramp", 0], env=env2)
for f in ("deploy.yaml", "env.yaml", "agent.yaml"):
    if (stage / f).exists(): (stage / "export" / f).write_bytes((stage / f).read_bytes())
(stage / "export" / "spec.json").write_text(json.dumps(spec, indent=1))
if a.gate:
    run([PY, "scripts/gate_score.py", "--policy", stage / "export" / "final.pt", "--out", stage / "export" / "gate", "--workers", 8])
print("done:", stage / "export" / "final.pt")
