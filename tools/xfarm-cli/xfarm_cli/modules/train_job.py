"""Runs on a GPU server, inside a job folder. Trains, then keeps what's needed for a submission."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

exp = sys.argv[1]
out = Path(os.environ["XTERRA_OUT"])
home = Path(os.environ["HOME"])
root = next(p for p in (home / "IITM15" / "xterra" / "tools" / "src",) if p.is_dir())
env = dict(os.environ, XFARM_ROOT=str(Path.cwd()), XFARM_PATHS__RUNS_DIR=str(out / "runs"), XFARM_STARTER_DIR=str(root / "dark"))
code = subprocess.call([sys.executable, "-m", "xfarm", "train", exp, "--no-eval", "--force"], env=env)
keep = out / "export"
keep.mkdir(exist_ok=True)
for summary in (out / "runs").rglob("train_summary.json"):
    run = summary.parent
    data = json.loads(summary.read_text(encoding="utf-8"))
    if data.get("exported_checkpoint"):
        ckpt = run / data["exported_checkpoint"]
        if ckpt.is_file():
            shutil.copyfile(ckpt, keep / "final_weights.pt")
    for name in ("policy/final.pt",):
        if (run / name).is_file():
            shutil.copyfile(run / name, keep / "final.pt")
    for params in run.rglob("params"):
        for f in ("deploy.yaml", "agent.yaml"):
            if (params / f).is_file():
                shutil.copyfile(params / f, keep / f)
sys.exit(code)
