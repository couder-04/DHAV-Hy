#!/usr/bin/env python3
"""Laptop-side helper: trigger an on-demand recording on the instance and fetch the mp4.

    python scripts/record_control.py trigger --host 1.2.3.4 --port 22222 [--seconds 10] [--camera chase|side|top]
    python scripts/record_control.py fetch   --host 1.2.3.4 --port 22222 [--dest results/videos]
    python scripts/record_control.py record  --host 1.2.3.4 --port 22222 --seconds 10 --camera side   # trigger, wait, fetch
    add --dry-run to print the commands only.

How the trigger works: run_policy.py (on the instance) polls /workspace/record.flag once per policy step. `trigger`
writes that file over SSH; the next step starts recording N seconds from the chosen camera, encodes an mp4 into
/workspace/isaac_eval/results/<run>/videos, and `fetch` rsyncs those folders back. `--http` instead sends the request
through an SSH tunnel to the localhost-only HTTP trigger (enable run.yaml record.http.enabled).
"""
from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

REMOTE_FLAG = "/workspace/record.flag"
REMOTE_RESULTS = "/workspace/isaac_eval/results"
HOST_RE = re.compile(r"^[A-Za-z0-9_.@-]+$")


def ssh_base(host: str, port: int, user: str, key: str | None) -> list[str]:
    assert HOST_RE.match(host) and HOST_RE.match(user), "suspicious host or user"
    cmd = ["ssh", "-p", str(int(port)), "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15"]
    if key:
        cmd += ["-i", key]
    return cmd + [f"{user}@{host}"]


def trigger_cmd(host, port, user, key, seconds, camera) -> list[str]:
    assert camera in ("chase", "side", "top") and 0.5 <= seconds <= 120
    return ssh_base(host, port, user, key) + [f"echo {shlex.quote(f'{seconds:g} {camera}')} > {REMOTE_FLAG}"]


def http_cmd(host, port, user, key, seconds, camera, http_port) -> list[str]:
    """One SSH call that curls the localhost-only trigger on the instance (no tunnel left open)."""
    assert camera in ("chase", "side", "top")
    url = f"http://127.0.0.1:{int(http_port)}/record?seconds={seconds:g}&camera={camera}"
    return ssh_base(host, port, user, key) + [f"curl -fsS {shlex.quote(url)}"]


def fetch_cmd(host, port, user, key, dest) -> list[str]:
    rsh = "ssh -p %d -o StrictHostKeyChecking=accept-new" % int(port) + (f" -i {shlex.quote(key)}" if key else "")
    return ["rsync", "-av", "--include=*/", "--include=*.mp4", "--include=*.png", "--exclude=*", "-e", rsh,
            f"{user}@{host}:{REMOTE_RESULTS}/", str(dest) + "/"]


def run(cmd, dry):
    print("$", " ".join(shlex.quote(c) for c in cmd))
    if dry:
        return 0
    return subprocess.run(cmd).returncode


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("trigger", "fetch", "record"))
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--user", default="root")
    ap.add_argument("--key", default=None, help="ssh private key path")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--camera", default="chase", choices=("chase", "side", "top"))
    ap.add_argument("--dest", default="results/videos")
    ap.add_argument("--http", action="store_true", help="use the localhost HTTP trigger on the instance")
    ap.add_argument("--http-port", type=int, default=8765)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.action in ("trigger", "record"):
        cmd = (http_cmd(a.host, a.port, a.user, a.key, a.seconds, a.camera, a.http_port) if a.http
               else trigger_cmd(a.host, a.port, a.user, a.key, a.seconds, a.camera))
        if run(cmd, a.dry_run):
            return 1
    if a.action == "record" and not a.dry_run:
        wait = a.seconds + 15
        print(f"waiting {wait:.0f} s for the recording to finish and encode ...")
        time.sleep(wait)
    if a.action in ("fetch", "record"):
        Path(a.dest).mkdir(parents=True, exist_ok=True)
        return run(fetch_cmd(a.host, a.port, a.user, a.key, a.dest), a.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
