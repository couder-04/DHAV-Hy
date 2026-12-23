#!/usr/bin/env python3
"""Policy inference latency on THIS machine (run it on the Pi 4: the robot's onboard compute is "equivalent to a
Raspberry Pi", and the policy must answer well inside its 20 ms / 50 Hz control period).

  python latency_check.py ~/xterra/dark/submission/final.pt [--threads 1] [--iters 2000]

Feeds random observations of the size deploy.yaml declares (num_one_step_obs x history_size), so stateful
TorchScript policies (routers, gear switches) run their normal path, not the reset path.
"""
from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hil"))   # controller, hwload live there

STOCK_PI4_MHZ = 1500.0
CU_WHEEL_PENALTY = 1.17
SAFE_P99_FRAC = 0.60   # <= 12.0 ms of 20.0 ms budget -> >= 8.0 ms headroom for 200 Hz motor/IMU daemons + L2 cache


def _read_cpu_freq_mhz() -> float | None:
    for p in ("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
              "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq"):
        fp = Path(p)
        if fp.exists():
            try:
                khz = float(fp.read_text().strip())
                if khz > 0:
                    return khz / 1000.0
            except (OSError, ValueError):
                pass
    return None


def _stock_scale(torch_version: str, freq_mhz: float | None, machine: str) -> float:
    if machine.lower() not in ("aarch64", "arm64"):
        return 1.0
    s = CU_WHEEL_PENALTY if (machine.lower() == "aarch64" and "+cu" in torch_version) else 1.0
    if freq_mhz is not None and freq_mhz > STOCK_PI4_MHZ + 25.0:
        s *= freq_mhz / STOCK_PI4_MHZ
    return s


def _bench_threads(pol, xs: list, iters: int, threads: int,
                   gap_ms: float = 0.0) -> tuple[tuple[int, ...], list[float]]:
    """Per-inference ms, sorted. gap_ms waits between calls: 0 is a tight loop (the budget question, "can this
    policy fit at all"), 20 is the policy period, which is how often a run actually calls it. The two differ by
    ~3x at the median, because back-to-back calls keep the weights in cache and a real one does not."""
    import torch
    from controller import check_torch_threads
    check_torch_threads(int(threads))
    torch.set_num_threads(threads)
    gap_s = max(0.0, float(gap_ms)) * 1e-3
    with torch.inference_mode():
        out = pol(xs[0])
        for i in range(100):
            pol(xs[i % len(xs)])
        ts = []
        for i in range(iters):
            if gap_s:
                time.sleep(gap_s)
            t0 = time.perf_counter()
            pol(xs[i % len(xs)])
            ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return tuple(out.shape), ts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--deploy", default=None)
    ap.add_argument("--threads", type=int, default=0,
                    help="0 (default) = test BOTH 1 thread AND 4 threads (PyTorch Pi 4 default); >0 = single setting")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--budget-ms", type=float, default=20.0)
    ap.add_argument("--load-sim", choices=("auto", "hw", "off"), default="auto",
                    help="benchmark with the robot's other 200 Hz onboard daemons running, so the numbers include "
                         "the L2 cache contention they cause (auto: on when running on the Pi itself)")
    ap.add_argument("--load-sim-kb", type=int, default=256, help="working set per onboard daemon (KiB of 1 MB L2)")
    a = ap.parse_args(argv)
    from hwload import LoadSim, resolve_load_sim
    import torch
    import yaml
    dep = Path(a.deploy) if a.deploy else Path(a.policy).with_name("deploy.yaml")
    d = yaml.safe_load(dep.read_text()) if dep.exists() else {}
    n1 = int(d.get("num_one_step_obs", 60))
    hist = int(d.get("history_size", d.get("history_length", 9) + 1))
    n = n1 * hist
    pol = torch.jit.load(a.policy, map_location="cpu")
    pol.eval()
    g = torch.Generator().manual_seed(0)
    xs = [0.3 * torch.randn(1, n, generator=g) for _ in range(64)]

    mach = platform.machine()
    freq = _read_cpu_freq_mhz()
    scale = _stock_scale(torch.__version__, freq, mach)
    is_aarch64_cu = mach.lower() == "aarch64" and "+cu" in torch.__version__
    if is_aarch64_cu:
        print(f"[latency] FAIRNESS WARNING: torch=={torch.__version__} on aarch64 is ~17% faster at 1T than stock "
              "+cpu and crashes (SIGILL) at threads>=2! Install the +cpu wheel to match real hardware.")
    if freq is not None and freq > STOCK_PI4_MHZ + 25.0:
        print(f"[latency] FAIRNESS WARNING: CPU clock is {freq:.0f} MHz vs stock Pi 4B {STOCK_PI4_MHZ:.0f} MHz.")

    if a.threads > 0:
        thread_list = [1] if (is_aarch64_cu and a.threads >= 2) else [a.threads]
    else:
        thread_list = [1] if is_aarch64_cu else [1, 4]

    load = LoadSim(enabled=resolve_load_sim(a.load_sim, mach), buf_kb=a.load_sim_kb)
    if load.enabled:
        print(f"[latency] with the robot's other onboard daemons running: "
              f"{', '.join(f'{k} {v:g} Hz' for k, v in load.rates.items())}, {load.buf_kb} KiB each")
    else:
        print("[latency] NOTE: measuring on an idle CPU. The real robot also runs its 200 Hz motor and IMU "
              "daemons on these cores (--load-sim hw to include them).")
    load.start()

    safe_limit_ms = SAFE_P99_FRAC * a.budget_ms
    all_ok = True
    try:
        for th in thread_list:
            shape, ts = _bench_threads(pol, xs, a.iters, th)
            p50, p99, mx = ts[len(ts) // 2], ts[int(0.99 * len(ts))], ts[-1]
            p99_stock = p99 * scale
            ok = p99_stock <= safe_limit_ms
            all_ok = all_ok and ok
            tag = f" (stock-1500MHz+cpu est p99 {p99_stock:.2f} ms, x{scale:.2f})" if scale > 1.001 else ""
            print(f"[latency] {Path(a.policy).name}: obs {n} ({n1} x {hist}) -> action {shape}, "
                  f"{th} thread(s), {a.iters} calls")
            print(f"[latency] p50 {p50:.2f} ms  p99 {p99:.2f} ms  max {mx:.2f} ms  mean {statistics.fmean(ts):.2f} ms"
                  f"{tag}  safe limit {safe_limit_ms:.1f}/{a.budget_ms:g} ms -> "
                  f"{'OK' if ok else 'TOO SLOW (insufficient headroom for 200 Hz motor/IMU daemons)'}")
    finally:
        load.close()
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
