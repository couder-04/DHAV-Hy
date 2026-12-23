"""xfarm `entry` for DHAV-Hy round 5: runs our supervisor (trainer + judge) on one GPU and copies the small results
to $XFARM_OUT. The bundled dark/ must win over the server's own dark, so it goes first on PYTHONPATH.

Test knobs (never set on the server): DHAV_TEST_PLAN (plan json to use), DHAV_DEVICE, DHAV_XFARM_CWD.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DARK = HERE / "dark"
OUT = Path(os.environ["XFARM_OUT"])
OUT.mkdir(parents=True, exist_ok=True)

plan = json.loads(Path(os.environ.get("DHAV_TEST_PLAN") or HERE / "plan.json").read_text())
plan["warm_dir"] = str(HERE / "warm")
# One GPU: every track sees it as cuda:0. Both GPUs of a node: each track keeps the gpu in the plan.
n_gpu = int(os.environ.get("XTERRA_NUM_GPUS") or "1")
if n_gpu < 2:
    for t in plan["tracks"]:
        t["gpu"] = 0
    plan["device"] = os.environ.get("DHAV_DEVICE", "cuda:0")
else:
    plan["device"] = os.environ.get("DHAV_DEVICE", "cuda:{gpu}")
# xfarm's own folder (config/xfarm.yaml) is XFARM_ROOT on the server, set by train_job.py
plan["xfarm"].update(bin=f"{sys.executable} -m xfarm", cwd=os.environ.get("DHAV_XFARM_CWD") or os.environ.get("XFARM_ROOT") or str(HERE))

# Working files (many eval folders) go under TMPDIR, which the runner does not publish; only the small results below do.
work = Path(tempfile.mkdtemp(prefix="sup_", dir=os.environ.get("TMPDIR") or None))
(work / "plan.json").write_text(json.dumps(plan, indent=1))
env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(DARK), os.environ.get("PYTHONPATH")])))
# The robot assets (licensed, never committed) are not in the bundle: copy them from the server's own dark.
A = DARK / "xterra_loco/mjlab/assets/dhav1w"
src = Path(os.environ.get("DHAV_ASSETS_DIR", "/nonexistent"))
for sub in ("xmls", "meshes", "urdf", "LICENSE"):
    if not (A / sub).exists():
        if not (src / sub).exists():
            sys.exit(f"[run_dhav] robot assets missing: {A / sub} not bundled and DHAV_ASSETS_DIR={src} has none")
        shutil.copytree(src / sub, A / sub) if (src / sub).is_dir() else shutil.copyfile(src / sub, A / sub)
chk = subprocess.run([sys.executable, "-c", "import xterra_loco; print(xterra_loco.__file__)"], env=env, capture_output=True, text=True, cwd=work)
print("[run_dhav] xterra_loco from:", chk.stdout.strip() or chk.stderr[-300:], flush=True)
if str(DARK) not in chk.stdout:
    sys.exit("[run_dhav] the bundled dark is not the one imported; refusing to train with the server's copy")
rc = subprocess.call([sys.executable, "scripts/kaggle_supervisor.py", str(work / "plan.json"), "--out", str(work / "sup")], cwd=DARK, env=env)
sup = work / "sup"


def keep(src: Path, dst: str = "") -> None:
    if src.is_dir():
        shutil.copytree(src, OUT / (dst or src.name), dirs_exist_ok=True)
    elif src.is_file():
        (OUT / (dst or src.name)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, OUT / (dst or src.name))


def publish(name: str, prefix: str) -> None:
    tr = sup / name
    keep(tr / "best.json", f"{prefix}best.json")
    keep(tr / "best.pt", f"{prefix}best.pt")
    keep(tr / "params", f"{prefix}params")
    fin = tr / "final"
    keep(fin / "metrics.json", f"{prefix}final/metrics.json")
    keep(fin / "dash.csv", f"{prefix}final/dash.csv")
    keep(fin / "export", f"{prefix}final/export")
    keep(fin / "xfarm_full" / "results.json", f"{prefix}final/xfarm_full/results.json")
    keep(fin / "xfarm_full" / "scenarios.csv", f"{prefix}final/xfarm_full/scenarios.csv")
    for lg in tr.glob("*/stdout.log"):
        (OUT / "logs").mkdir(exist_ok=True)
        (OUT / "logs" / f"{name}_{lg.parent.name}.tail.log").write_text(
            "".join(lg.read_text(errors="replace").splitlines(True)[-1500:]))


for f in ("checkpoints.csv", "progress.jsonl", "supervisor.log"):
    keep(sup / f)
names = [t["name"] for t in plan["tracks"]]
for i, name in enumerate(names):
    publish(name, "" if i == 0 else f"{name}/")

# metrics.jsonl for xfarm's plots. The two GPUs write the same log at once, so each tag keeps its own iteration.
rows = []
prog = sup / "progress.jsonl"
for line in prog.read_text().splitlines() if prog.exists() else []:
    r = json.loads(line)
    if "S" not in r:
        continue
    row = {"iteration": r["k"], "tag": r["tag"], "k": r["k"], "track": r.get("track"),
           "reward/judge_neg_S": -r["S"], "achieved/speed_mps": r["v"], "judge/S": r["S"], "judge/T": r["T"],
           "judge/drift_deg": r["drift"], "judge/leg_sat80_run_s": r["leg_sat80_run_s"], "judge/y100_m": r["y100"]}
    for k, v in r.items():
        if k.startswith("x_") and isinstance(v, (int, float)) and not isinstance(v, bool):
            row["xfarm/" + k[2:]] = v
    rows.append(row)
(OUT / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"[run_dhav] supervisor exit {rc}; {len(rows)} judged checkpoints; results in {OUT}", flush=True)
shutil.rmtree(work, ignore_errors=True)
sys.exit(rc)
