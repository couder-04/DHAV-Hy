#!/usr/bin/env python3
"""Foreground-sliced local queue dispatcher & follower for Round-C Rudra jobs."""
import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GPU_RUNNER = REPO_ROOT / "GPU_Runner"
sys.path.insert(0, str(GPU_RUNNER))

from gpu_runner import jobs as J  # noqa: E402
from gpu_runner.service import Service  # noqa: E402


def check_rudra_cm() -> bool:
    p = subprocess.run(
        ["ssh", "-O", "check", "-o", "ControlPath=/Users/par_04/.xterra/cm-rudra", "rudra"],
        capture_output=True,
        text=True,
    )
    return p.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job_ids", nargs="+")
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--max-seconds", type=int, default=1500)
    args = ap.parse_args()

    svc = Service(repo=GPU_RUNNER)
    t0 = time.time()
    last_sig = None
    print(f"[watcher] Polling Rudra for {args.job_ids} (slice={args.max_seconds}s, interval={args.interval}s)", flush=True)

    while True:
        if not check_rudra_cm():
            print("[watcher] Rudra ControlMaster socket is no longer active; stopping slice cleanly.", flush=True)
            return 3

        scan = svc.scan()
        rudra_slots = scan.get("rudra", [])
        n_free = len(rudra_slots) if isinstance(rudra_slots, list) else -1

        states = {}
        for jid in args.job_ids:
            job = svc.ledger.jobs.get(jid)
            if not job:
                continue
            if job["state"] == "queued":
                started = svc.start(job, scan=scan)
                if started:
                    print(svc.redact(f"[watcher] STARTED {jid} on {job.get('server')} slot={job.get('slot')} slurm={job.get('slurm_id')}"), flush=True)
                    scan = svc.scan()
            elif job["state"] in ("running", "submitting"):
                svc.follow(job)
            states[jid] = (job["state"], job.get("server"), job.get("slot"), job.get("slurm_id"))

        sig = (n_free, tuple( sorted((k, v) for k, v in states.items()) ))
        elapsed = int(time.time() - t0)
        if sig != last_sig or elapsed % 300 < args.interval:
            ts = time.strftime("%H:%M:%S")
            print(svc.redact(f"[{ts} +{elapsed}s] rudra_free_nodes={n_free} | {states}"), flush=True)
            last_sig = sig

        if states and all(v[0] in J.FINAL for v in states.values()):
            print(svc.redact(f"[watcher] ALL DONE: {states}"), flush=True)
            return 0

        if time.time() - t0 + args.interval > args.max_seconds:
            print(svc.redact(f"[watcher] Slice limit ({args.max_seconds}s) reached; continuing in next slice. Current: {states}"), flush=True)
            return 2

        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
