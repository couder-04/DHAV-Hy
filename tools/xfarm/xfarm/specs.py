"""``xfarm specs``: this machine's hardware, and whether it can train / evaluate locally.

Verdicts (``verdict(specs, mode)``):

* ``train`` (mjlab): Linux + an NVIDIA CUDA GPU. Below ``TRAIN_MIN_VRAM_GB`` it refuses (use
  Kaggle). Below ``TRAIN_REF_VRAM_GB`` (the 16 GB Kaggle GPU the experiment defaults are
  sized for) ``task.num_envs`` is scaled down with a warning.
* ``eval`` (frozen-suite envsuite eval, CPU MuJoCo): any OS. Refuses only on a nearly full
  disk or tiny RAM; warns when the run will be slow.

Everything is read without third-party packages; torch is used only if it is installed.
"""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

TRAIN_MIN_VRAM_GB = 8.0     # mjlab + rsl_rl with a few hundred envs; below this: Kaggle
TRAIN_REF_VRAM_GB = 16.0    # experiment num_envs defaults are sized for a 16 GB Kaggle GPU
TRAIN_MIN_NUM_ENVS = 512    # fewer envs than this make PPO too noisy to be worth a local run
TRAIN_ENVS_STEP = 256
TRAIN_MIN_RAM_GB, TRAIN_WARN_RAM_GB = 8.0, 16.0
TRAIN_MIN_DISK_GB, TRAIN_WARN_DISK_GB = 5.0, 20.0
EVAL_MIN_RAM_GB, EVAL_WARN_RAM_GB = 2.0, 8.0
EVAL_MIN_DISK_GB, EVAL_WARN_DISK_GB = 1.0, 5.0
EVAL_WARN_CORES = 4

KAGGLE_HINT = "train remotely instead: `xfarm submit <exp> --target kaggle`"


# ---- probes -----------------------------------------------------------------------------
def _ram_gb() -> float | None:
    try:
        if sys.platform.startswith("win"):
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS(); m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))  # type: ignore[attr-defined]
            return m.ullTotalPhys / 2**30
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True,
                                 encoding="utf-8", timeout=10).stdout.strip()
            return int(out) / 2**30
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    except Exception:  # noqa: BLE001
        return None


def _nvidia_smi() -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True,
                           encoding="utf-8", timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return []
    gpus = []
    for line in p.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) >= 2:
            try:
                gpus.append({"name": parts[0], "vram_gb": round(float(parts[1]) / 1024, 1),
                             "driver": parts[2] if len(parts) > 2 else None, "source": "nvidia-smi"})
            except ValueError:
                pass
    return gpus


def _torch_info() -> dict:
    try:
        import torch
    except Exception:  # noqa: BLE001
        return {"torch": None}
    info: dict = {"torch": torch.__version__, "cuda_available": False, "cuda": torch.version.cuda, "mps": False}
    try:
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["gpus"] = [{"name": torch.cuda.get_device_name(i),
                             "vram_gb": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 1),
                             "source": "torch"} for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001
        pass
    try:
        info["mps"] = bool(torch.backends.mps.is_available())
    except Exception:  # noqa: BLE001
        pass
    return info


def collect(disk_path: str | Path = ".") -> dict:
    """Probe this machine. Pure data: ``verdict`` decides."""
    p = Path(disk_path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        free = shutil.disk_usage(p).free / 2**30
    except OSError:
        free = None
    from .evaluate import _available_mb
    avail = _available_mb()
    t = _torch_info()
    gpus = _nvidia_smi() or t.get("gpus") or []
    ram = _ram_gb()
    return {"os": platform.system(), "os_release": platform.release(), "machine": platform.machine(),
            "python": sys.version.split()[0], "cpu_cores": os.cpu_count() or 1,
            "ram_gb": round(ram, 1) if ram else None,
            "ram_available_gb": round(avail / 1024, 1) if avail else None,
            "disk_free_gb": round(free, 1) if free is not None else None, "disk_path": str(p),
            "gpus": gpus, "cuda": t.get("cuda") if t.get("cuda_available") else None,
            "cuda_available": bool(t.get("cuda_available")) or bool(gpus and t.get("torch") is None),
            "torch": t.get("torch"), "mps": bool(t.get("mps"))}


# ---- verdicts ---------------------------------------------------------------------------
def scale_num_envs(num_envs: int, vram_gb: float) -> int:
    """``num_envs`` that fits ``vram_gb`` (linear in VRAM vs the 16 GB reference, step 256)."""
    if vram_gb >= TRAIN_REF_VRAM_GB:
        return int(num_envs)
    n = int(num_envs * vram_gb / TRAIN_REF_VRAM_GB) // TRAIN_ENVS_STEP * TRAIN_ENVS_STEP
    return max(min(TRAIN_MIN_NUM_ENVS, int(num_envs)), n)


def verdict(s: dict, mode: str, num_envs: int | None = None) -> dict:
    """``{"mode", "ok", "reasons" (why not), "warnings", ...}`` for ``train`` or ``eval``."""
    reasons: list[str] = []
    warn: list[str] = []
    ram, disk, cores = s.get("ram_gb"), s.get("disk_free_gb"), s.get("cpu_cores") or 1
    out: dict = {"mode": mode}
    if mode == "train":
        if s.get("os") != "Linux":
            reasons.append(f"mjlab training needs Linux + an NVIDIA CUDA GPU (this is {s.get('os')}"
                           + (", MPS is not supported by mjlab" if s.get("mps") else "") + ")")
        gpus = s.get("gpus") or []
        vram = max((g.get("vram_gb") or 0 for g in gpus), default=0.0)
        if not gpus or not s.get("cuda_available"):
            reasons.append("no CUDA GPU found (nvidia-smi / torch.cuda)")
        elif vram < TRAIN_MIN_VRAM_GB:
            reasons.append(f"GPU has {vram:g} GB VRAM; local training needs >= {TRAIN_MIN_VRAM_GB:g} GB")
        if ram is not None and ram < TRAIN_MIN_RAM_GB:
            reasons.append(f"{ram:g} GB RAM; training needs >= {TRAIN_MIN_RAM_GB:g} GB")
        elif ram is not None and ram < TRAIN_WARN_RAM_GB:
            warn.append(f"{ram:g} GB RAM (< {TRAIN_WARN_RAM_GB:g} GB): eval after training may be slow")
        if disk is not None and disk < TRAIN_MIN_DISK_GB:
            reasons.append(f"{disk:g} GB free disk; training needs >= {TRAIN_MIN_DISK_GB:g} GB (checkpoints, videos)")
        elif disk is not None and disk < TRAIN_WARN_DISK_GB:
            warn.append(f"{disk:g} GB free disk (< {TRAIN_WARN_DISK_GB:g} GB)")
        if cores < 4:
            warn.append(f"{cores} CPU cores: the eval after training will be slow")
        out["vram_gb"] = vram
        if num_envs:
            n = scale_num_envs(num_envs, vram) if vram else int(num_envs)
            if n != num_envs:
                warn.append(f"num_envs {num_envs} -> {n} to fit {vram:g} GB VRAM (defaults assume "
                            f"{TRAIN_REF_VRAM_GB:g} GB); expect lower sample throughput than Kaggle")
            out["num_envs"] = n
    elif mode == "eval":
        if ram is not None and ram < EVAL_MIN_RAM_GB:
            reasons.append(f"{ram:g} GB RAM; eval needs >= {EVAL_MIN_RAM_GB:g} GB")
        elif ram is not None and ram < EVAL_WARN_RAM_GB:
            warn.append(f"{ram:g} GB RAM (< {EVAL_WARN_RAM_GB:g} GB): few parallel workers, slow eval")
        if disk is not None and disk < EVAL_MIN_DISK_GB:
            reasons.append(f"{disk:g} GB free disk; eval needs >= {EVAL_MIN_DISK_GB:g} GB (videos, step logs)")
        elif disk is not None and disk < EVAL_WARN_DISK_GB:
            warn.append(f"{disk:g} GB free disk (< {EVAL_WARN_DISK_GB:g} GB): use --no-video")
        out["workers"] = eval_workers(s)
        if out["workers"] < EVAL_WARN_CORES:
            warn.append(f"{out['workers']} eval worker(s) on {cores} cores: the full suite may take hours; "
                        "try --no-video or --scenarios")
    else:
        raise ValueError(f"unknown mode {mode!r} (train|eval)")
    out.update(ok=not reasons, reasons=reasons, warnings=warn)
    if reasons and mode == "train":
        out["hint"] = KAGGLE_HINT
    return out


def eval_workers(s: dict) -> int:
    """Parallel eval workers: cores - 1 (leave one for the OS), capped by RAM at ~1.2 GB each."""
    from .evaluate import MB_PER_WORKER
    n = max(1, (s.get("cpu_cores") or 1) - 1)
    ram = s.get("ram_available_gb") or s.get("ram_gb")
    if ram:
        n = min(n, max(1, int((ram * 1024 - 500) // MB_PER_WORKER)))
    return max(1, n)


def gate(mode: str, force: bool = False, num_envs: int | None = None, specs: dict | None = None,
         disk_path: str | Path = ".", echo=print) -> dict:
    """Check specs for ``mode``; print warnings; raise RuntimeError unless ok or ``force``."""
    s = specs if specs is not None else collect(disk_path)
    v = verdict(s, mode, num_envs=num_envs)
    for w in v["warnings"]:
        echo(f"[xfarm][warn] specs: {w}")
    if not v["ok"]:
        msg = f"this machine can't {mode} locally: " + "; ".join(v["reasons"])
        if not force:
            raise RuntimeError(msg + (f". {v['hint']}" if v.get("hint") else "") + " (override: --force)")
        echo(f"[xfarm][warn] {msg} (--force: running anyway)")
    v["specs"] = s
    v["forced"] = bool(force and not v["ok"])
    return v


def format_specs(s: dict) -> str:
    gp = ", ".join(f"{g['name']} {g.get('vram_gb')} GB" for g in s.get("gpus") or []) or "none"
    rows = [("os", f"{s['os']} {s.get('os_release', '')} ({s.get('machine')}), python {s.get('python')}"),
            ("cpu cores", s.get("cpu_cores")), ("ram", f"{s.get('ram_gb')} GB (available {s.get('ram_available_gb')} GB)"),
            ("disk free", f"{s.get('disk_free_gb')} GB at {s.get('disk_path')}"),
            ("gpu", gp), ("cuda", s.get("cuda") or ("available" if s.get("cuda_available") else "no")),
            ("mps", "yes" if s.get("mps") else "no"), ("torch", s.get("torch") or "not installed")]
    return "\n".join(f"  {k:<10} {v}" for k, v in rows)


def report(specs: dict | None = None, as_json: bool = False, num_envs: int | None = None) -> int:
    s = specs if specs is not None else collect()
    vs = [verdict(s, "train", num_envs=num_envs), verdict(s, "eval")]
    if as_json:
        print(json.dumps({"specs": s, "verdicts": vs}, indent=2))
        return 0
    print(format_specs(s))
    for v in vs:
        extra = f" (num_envs {v['num_envs']})" if v.get("num_envs") else (
            f" ({v['workers']} workers)" if v.get("workers") else "")
        print(f"[{'ok  ' if v['ok'] else 'FAIL'}] local {v['mode']}{extra if v['ok'] else ''}")
        for r in v["reasons"]:
            print(f"        - {r}")
        for w in v["warnings"]:
            print(f"        ! {w}")
        if v.get("hint"):
            print(f"        > {v['hint']}")
    return 0


def doctor_rows(specs: dict | None = None) -> list[tuple[str, bool | None, str]]:
    """``xfarm doctor`` rows: never FAIL (remote training stays available), only ok / warn."""
    s = specs if specs is not None else collect()
    rows = []
    for mode in ("train", "eval"):
        v = verdict(s, mode)
        msg = "ok" if v["ok"] else "; ".join(v["reasons"])
        if v["warnings"]:
            msg += " | " + "; ".join(v["warnings"])
        rows.append((f"local {mode}", True if v["ok"] and not v["warnings"] else None, msg))
    return rows
