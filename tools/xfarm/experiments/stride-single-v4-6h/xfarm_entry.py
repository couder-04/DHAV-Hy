"""xfarm entry for the stride single-network bundle (bundle/START_HERE.md).

Runs bundle/sprint/pipeline/run_final.py with the bundle's own Python environment (torch + JAX/MJX), which must
already exist on the server: STRIDE_VENV, default /scratch/stanishq.iitp/xterra/stride_v4/.venv_recovery on Rudra.
Smoke test, then three PPO stages sized from the measured smoke speed to fit STRIDE_HOURS, then the bundle's own
judging. Falls back to 24576 bots if the first launch fails before its smoke test passes (for example out of memory).
Keeps final.pt, deploy*.yaml and report.txt in $XTERRA_OUT/export, and writes $XFARM_OUT/metrics.jsonl.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "bundle"
VENV = Path(os.environ.get("STRIDE_VENV", "/scratch/stanishq.iitp/xterra/stride_v4/.venv_recovery"))
PY = VENV / "bin" / "python"
HOURS = float(os.environ.get("STRIDE_HOURS", "3.5"))       # smoke + training; self-tests run before, judging after
FALLBACK_BOTS = 24576
out_x = Path(os.environ["XFARM_OUT"])
keep = Path(os.environ.get("XTERRA_OUT") or out_x) / "export"
bots = int(os.environ.get("XFARM_BOTS") or 32768)
cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 8


def launch(n, hours):
    out = BUNDLE / "sprint" / "pipeline" / "out" / f"run_{n}"
    cmd = [str(PY), "-u", str(BUNDLE / "sprint" / "pipeline" / "run_final.py"), "--go", "--auto-iterations",
           "--save-interval", "50", "--workers", str(cpus), "--train-threads", str(max(1, cpus // 2)),
           "--envs", str(n), "--hours", f"{hours:.2f}", "--out", str(out)]
    print("[stride]", " ".join(cmd), flush=True)
    env = dict(os.environ, TORCH_MEM_FRACTION=os.environ.get("TORCH_MEM_FRACTION", "0.90"))
    return subprocess.call(cmd, cwd=BUNDLE, env=env), out


def metrics(out):
    """Stage metrics.csv files -> one metrics.jsonl with a running iteration count, for xfarm's graphs."""
    lines, base = [], 0
    for stage in ("stage0", "stage1", "stage2"):
        f = out / stage / "metrics.csv"
        if not f.is_file():
            continue
        rows = list(csv.DictReader(f.open()))
        for i, r in enumerate(rows, 1):
            row = {"iteration": base + i, "stage": stage}
            for k, v in r.items():
                try:
                    x = float(v)
                except (TypeError, ValueError):
                    continue
                if x == x and k != "iteration":
                    row[("reward/" + k[2:]) if k.startswith("r_") else ("loss/" + k) if k in ("surrogate", "value", "entropy", "distill", "distill2", "anchor", "sym") else k] = x
            if "top_vx" in row:
                row["achieved/speed_mps"] = row["top_vx"]
            lines.append(json.dumps(row))
        base += len(rows)
    (out_x / "metrics.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""))


def main():
    if not PY.is_file():
        print(f"[stride] The bundle's Python environment is missing: {PY}. Build it with bundle/sprint/pipeline/SETUP_RECOVERY.sh.", flush=True)
        return 2
    t0 = time.time()
    code, out = launch(bots, HOURS)
    if code != 0 and not (out / "SMOKE_PASSED.json").exists() and bots > FALLBACK_BOTS:
        left = HOURS - (time.time() - t0) / 3600
        print(f"[stride] {bots} bots failed before the smoke test passed (exit {code}); retrying with {FALLBACK_BOTS}, {left:.2f} h", flush=True)
        if left > 0.5:
            code, out = launch(FALLBACK_BOTS, left)
    keep.mkdir(parents=True, exist_ok=True)
    final = out / "final_eval" / "final"
    for name in ("final.pt", "deploy.yaml", "deploy_stick6.5.yaml", "report.txt"):
        if (final / name).is_file():
            shutil.copyfile(final / name, keep / name)
    for name in ("plan.json", "SMOKE_PASSED.json", "AUTO_ITERATIONS.json", "screen_index.json"):
        if (out / name).is_file():
            shutil.copyfile(out / name, out_x / name)
    metrics(out)
    if (final / "report.txt").is_file():
        print((final / "report.txt").read_text(), flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
