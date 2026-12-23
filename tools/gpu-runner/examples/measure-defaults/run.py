"""Measure real training on this server: VRAM and time per iteration at growing bot counts.

Runs dark's own trainer on the high-speed task, a few iterations per size. Before each size it predicts
the memory needed and skips the size if that would not leave a safety margin on a possibly shared GPU.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from gpu_runner_defaults import fit_vram, predict_gib

SIZES = (256, 1024, 4096)
ITERATIONS = 12
MARGIN_GIB = 3.0
TIME_LIMIT_S = 900
TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1"
TRAIN = Path(os.environ["DHAV_ASSETS_DIR"]).parents[3] / "scripts" / "mjlab" / "train.py"
OUT = Path(os.environ["XTERRA_OUT"])
ITER_LINE = re.compile(r"Learning iteration (\d+)/\d+")


def free_gib():
    """Free memory on this job's GPU, read in a short-lived process so this one holds no GPU memory."""
    code = "import torch; f, t = torch.cuda.mem_get_info(0); print(f, t, torch.cuda.get_device_name(0))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180).stdout.strip()
    free, total, name = out.split(maxsplit=2)
    return int(free) / 2**30, int(total) / 2**30, name


def session_vram_gib(sid):
    """GPU memory used by the processes of one session. None if this server does not report it."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    total, seen = 0, False
    for line in out.splitlines():
        pid, _, mib = line.partition(",")
        got = subprocess.run(["ps", "-o", "sid=", "-p", pid.strip()], capture_output=True, text=True).stdout.strip()
        if got == str(sid) and mib.strip().isdigit():
            total, seen = total + int(mib), True
    return total / 1024 if seen else None


def measure(bots, workdir):
    workdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    args = [sys.executable, str(TRAIN), "--task", TASK, "--num_envs", str(bots), "--max_iterations", str(ITERATIONS),
            "--device", "cuda:0", "--run_name", f"measure_{bots}", "--logger", "tensorboard"]
    p = subprocess.Popen(args, cwd=workdir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    peak = [0.0]
    stop = threading.Event()

    def sample():
        while not stop.wait(2.0):
            now = session_vram_gib(p.pid)
            if now:
                peak[0] = max(peak[0], now)

    threading.Thread(target=sample, daemon=True).start()
    timer = threading.Timer(TIME_LIMIT_S, p.kill)
    timer.start()
    times, tail = [], []
    for line in p.stdout:
        tail = (tail + [line.rstrip()])[-25:]
        if ITER_LINE.search(line):
            times.append(time.time())
            print(f"  {bots} bots, iteration {len(times)}: peak {peak[0]:.2f} GiB", flush=True)
    code = p.wait()
    timer.cancel()
    stop.set()
    shutil.rmtree(workdir, ignore_errors=True)
    steady = times[2:]      # the first iterations include start-up
    per_iter = (steady[-1] - steady[0]) / (len(steady) - 1) if len(steady) >= 2 else None
    return {"bots": bots, "exit": code, "peak_gib": round(peak[0], 2) if peak[0] else None, "iterations": len(times),
            "s_per_iter": round(per_iter, 2) if per_iter else None, "tail": tail[-10:] if code else []}


def main():
    free, total, name = free_gib()
    print(f"GPU {name}: {free:.1f} of {total:.1f} GiB free", flush=True)
    res = {"gpu": name, "total_gib": round(total, 1), "free_at_start_gib": round(free, 1), "margin_gib": MARGIN_GIB,
           "sizes": [], "skipped": []}
    points = []
    for bots in SIZES:
        free, _, _ = free_gib()
        # dark's own note: 1536 bots at about 89% of 6 GB, so under 4 MiB per bot.
        need = predict_gib(points, bots, worst_mib_per_bot=4.0) if points else 2.0 + bots * 4.0 / 1024
        if need + MARGIN_GIB > free:
            why = f"needs about {need:.1f} GiB plus {MARGIN_GIB:g} margin, {free:.1f} free"
            print(f"[{bots}] skipped: {why}", flush=True)
            res["skipped"].append({"bots": bots, "why": why})
            continue
        print(f"[{bots}] measuring (expect up to {need:.1f} GiB, {free:.1f} free)", flush=True)
        got = measure(bots, OUT / "tmp_measure")
        print(f"[{bots}] exit {got['exit']}, peak {got['peak_gib']} GiB, {got['s_per_iter']} s per iteration", flush=True)
        for line in got["tail"]:
            print("   ", line[:150], flush=True)
        res["sizes"].append(got)
        if got["exit"] == 0 and got["peak_gib"]:
            points.append((bots, got["peak_gib"]))
        (OUT / "measured.json").write_text(json.dumps(res, indent=1))
    if len(points) >= 2:
        base, per = fit_vram(points)
        res["base_gib"], res["per_bot_mib"] = round(base, 2), round(per, 3)
        print(f"fit: {base:.2f} GiB base + {per:.3f} MiB per bot", flush=True)
    (OUT / "measured.json").write_text(json.dumps(res, indent=1))
    if not res["sizes"]:
        print("measured nothing: no slice had enough free memory", flush=True)
        raise SystemExit(3)
    print("done", flush=True)


if __name__ == "__main__":
    main()
