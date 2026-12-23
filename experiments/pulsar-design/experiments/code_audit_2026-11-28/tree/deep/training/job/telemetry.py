"""Telemetry for S2 job 1 (contract E): every 5 s, per card, utilisation, memory and power from nvidia-smi (a stub
row with source "stub" when there is no nvidia-smi), plus the node (load, RAM) and the scheduler's progress
(updates/s of the live runs, GPU work left, projected finish) -> telemetry.csv in the job folder.

The judge of the job is updates/s and the finish time, not % memory (test plan 20.2); the report draws both.
"""
import csv
import os
import subprocess
import threading
import time
from pathlib import Path

FIELDS = ["time", "t_s", "gpu", "source", "util_pct", "mem_used_mib", "mem_total_mib", "power_w", "load1",
          "ram_used_gb", "running", "pending", "gpu_runs", "ups", "gpu_work_left_s", "projected_finish_s"]
QUERY = "index,utilization.gpu,memory.used,memory.total,power.draw"


def nvidia_smi(timeout=10):
    """[{gpu, util_pct, mem_used_mib, mem_total_mib, power_w}] or None when nvidia-smi is missing or fails."""
    try:
        p = subprocess.run(["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    rows = []
    for line in p.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 5:
            continue

        def num(x):
            try:
                return float(x)
            except ValueError:
                return float("nan")
        rows.append({"gpu": int(num(parts[0])), "util_pct": num(parts[1]), "mem_used_mib": num(parts[2]),
                     "mem_total_mib": num(parts[3]), "power_w": num(parts[4])})
    return rows


def node():
    out = {"load1": float("nan"), "ram_used_gb": float("nan")}
    try:
        out["load1"] = os.getloadavg()[0]
        mem = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            mem[k] = int(v.split()[0])
        out["ram_used_gb"] = round((mem["MemTotal"] - mem["MemAvailable"]) / 2 ** 20, 2)
    except (OSError, KeyError, ValueError):
        pass
    return out


class Telemetry:
    """Background sampler. progress: fn() -> dict (scheduler.progress), gpus: cards to write stub rows for."""

    def __init__(self, out, gpus=(0,), every=5.0, progress=None, smi=nvidia_smi, t0=None):
        self.path = Path(out) / "telemetry.csv"
        self.gpus, self.every, self.progress, self.smi = list(gpus), float(every), progress, smi
        self.t0 = t0 or time.time()
        self._stop = threading.Event()
        self._th = None
        self.samples = 0

    def sample(self):
        """One set of rows (one per card), appended to telemetry.csv."""
        now = time.time()
        smi = self.smi()
        nd = node()
        pr = {}
        if self.progress is not None:
            try:
                pr = self.progress() or {}
            except Exception:                          # noqa: BLE001 - telemetry never stops the job
                pr = {}
        gpu_rows = smi if smi else [{"gpu": g, "util_pct": float("nan"), "mem_used_mib": float("nan"),
                                     "mem_total_mib": float("nan"), "power_w": float("nan")} for g in self.gpus]
        rows = []
        for g in gpu_rows:
            rows.append({"time": time.strftime("%H:%M:%S", time.localtime(now)), "t_s": round(now - self.t0, 2),
                         "source": "nvidia-smi" if smi else "stub", **g, **nd,
                         **{k: pr.get(k) for k in ("running", "pending", "gpu_runs", "ups", "gpu_work_left_s",
                                                   "projected_finish_s")}})
        new = not self.path.exists()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerows(rows)
        self.samples += 1
        return rows

    def _loop(self):
        while not self._stop.is_set():
            t = time.time()
            try:
                self.sample()
            except Exception:                          # noqa: BLE001
                pass
            self._stop.wait(max(0.0, self.every - (time.time() - t)))

    def start(self):
        if self._th is None:
            self._th = threading.Thread(target=self._loop, daemon=True, name="s2telemetry")
            self._th.start()
        return self

    def stop(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=self.every + 5)


def read(path):
    """telemetry.csv -> list of dicts with numbers as floats (blank -> nan)."""
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for r in csv.DictReader(open(p)):
        row = {}
        for k, v in r.items():
            if k in ("time", "source"):
                row[k] = v
            else:
                try:
                    row[k] = float(v) if v not in ("", "None") else float("nan")
                except ValueError:
                    row[k] = float("nan")
        out.append(row)
    return out
