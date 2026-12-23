#!/usr/bin/env python3
"""A/B timing benchmark for two versions of a 50 Hz control policy (TorchScript) on a Raspberry Pi.

Usage:  python3 bench.py            (run from inside this folder; writes results/)

policy_A.pt and policy_B.pt are two builds of the same policy (B is the speed-optimised one). Both get the same
fixed recorded inputs (inputs.npz: 4 episodes x 1500 steps). policy.reset() is called at the start of each episode.
Time is measured with time.perf_counter_ns around the single call `policy(obs)` under torch.no_grad().

For each policy, in this order: A1, B1, A4, B4, A-paced, B-paced
  back-to-back, torch threads = 1 and 4 : pure compute time per step, 6000 steps
  paced 50 Hz loop, threads = 1         : the call starts every 20 ms (absolute-time scheduler, like a control loop);
                                          records compute time, wake-up jitter and deadline misses
Output checks: each policy vs the x86 reference outputs, and B vs A on this Pi (same CPU, so this is the fair one).
Small float differences are expected; they are reported, not treated as failure.
"""
import hashlib, json, os, platform, subprocess, sys, time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
EXPECTED = {
    "policy_A.pt": "1158f90c5c40eb5eb9ba090ab6911f860ea2cf4480e2689d17cde1a17635b581",
    "policy_B.pt": "6d71eb45c24dfc725f960aa80783c55cf03105acc2136f24094b7ae728e2dd64",
}
PERIOD_NS = 20_000_000  # 50 Hz
WARMUP_STEPS = 200


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"unavailable ({e})"


def temp_c():
    return sh("for z in /sys/class/thermal/thermal_zone*/temp; do cat $z; done | head -1")


def system_info():
    return {
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": platform.machine(),
        "kernel": sh("uname -srm"),
        "os_release": sh("grep PRETTY_NAME /etc/os-release"),
        "pi_model": sh("cat /proc/device-tree/model | tr -d '\\0'"),
        "cpu_cores": os.cpu_count(),
        "mem_total": sh("grep MemTotal /proc/meminfo"),
        "governor": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "cur_freq_khz": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
        "max_freq_khz": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"),
        "temp_millideg_c": temp_c(),
        "throttled": sh("vcgencmd get_throttled 2>/dev/null"),
        "loadavg": sh("cat /proc/loadavg"),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
    }


def stats(ns):
    ms = np.asarray(ns, dtype=np.float64) / 1e6
    return {k: round(float(v), 4) for k, v in {
        "n": ms.size, "mean_ms": ms.mean(), "median_ms": np.median(ms), "p90_ms": np.percentile(ms, 90),
        "p99_ms": np.percentile(ms, 99), "p99_9_ms": np.percentile(ms, 99.9), "max_ms": ms.max(),
        "std_ms": ms.std(), "over_10ms": int((ms > 10).sum()), "over_20ms": int((ms > 20).sum())}.items()}


def load(name):
    return torch.jit.load(name, map_location="cpu").eval()


def run_back_to_back(policy, X):
    times, outs = [], np.zeros((X.shape[0], X.shape[1], 16), np.float32)
    with torch.no_grad():
        policy.reset()
        x0 = torch.from_numpy(X[0, 0:1].copy())
        for _ in range(WARMUP_STEPS):
            policy(x0)
        for ep in range(X.shape[0]):
            policy.reset()
            for s in range(X.shape[1]):
                obs = torch.from_numpy(X[ep, s:s + 1])
                t0 = time.perf_counter_ns()
                y = policy(obs)
                times.append(time.perf_counter_ns() - t0)
                outs[ep, s] = y[0].numpy()
    return times, outs


def run_paced(policy, X):
    compute, jitter, misses = [], [], 0
    with torch.no_grad():
        policy.reset()
        x0 = torch.from_numpy(X[0, 0:1].copy())
        for _ in range(WARMUP_STEPS):
            policy(x0)
        next_tick = time.perf_counter_ns() + PERIOD_NS
        for ep in range(X.shape[0]):
            policy.reset()
            for s in range(X.shape[1]):
                obs = torch.from_numpy(X[ep, s:s + 1])
                while True:  # coarse sleep, then short spin, to wake as close to the tick as possible
                    rem = next_tick - time.perf_counter_ns()
                    if rem <= 0:
                        break
                    if rem > 2_000_000:
                        time.sleep((rem - 1_500_000) / 1e9)
                t_wake = time.perf_counter_ns()
                policy(obs)
                t_done = time.perf_counter_ns()
                jitter.append(t_wake - next_tick)
                compute.append(t_done - t_wake)
                if t_done > next_tick + PERIOD_NS:
                    misses += 1
                next_tick += PERIOD_NS
                if t_done > next_tick:  # overran: realign instead of bursting to catch up
                    next_tick = t_done + PERIOD_NS - (t_done - next_tick) % PERIOD_NS
    return compute, jitter, misses


def main():
    os.chdir(HERE)
    os.makedirs("results", exist_ok=True)
    for name, want in EXPECTED.items():
        got = hashlib.sha256(open(name, "rb").read()).hexdigest()
        if got != want:
            sys.exit(f"ERROR: {name} SHA-256 is {got}, expected {want}. Do not continue; report this.")
    data = np.load("inputs.npz")
    X, Yref = data["inputs"], data["ref_outputs"]
    info = system_info()
    print(json.dumps(info, indent=2))
    report = {"system_before": info, "sha256": EXPECTED, "results": {}}
    outs_pi = {}

    for threads in (1, 4):
        for tag in ("A", "B"):
            torch.set_num_threads(threads)
            policy = load(f"policy_{tag}.pt")
            print(f"\n[{tag}] back-to-back, threads={threads} ...", flush=True)
            times, outs = run_back_to_back(policy, X)
            diff = np.abs(outs - Yref)
            st = stats(times)
            st["output_max_abs_diff_vs_x86_reference"] = float(diff.max())
            st["output_steps_diff_over_1e-3"] = int((diff.max(axis=2) > 1e-3).sum())
            st["temp_millideg_c_after"] = temp_c()
            report["results"][f"{tag}_back_to_back_threads{threads}"] = st
            np.save(f"results/times_{tag}_back_to_back_threads{threads}.npy", np.asarray(times, np.int64))
            if threads == 1:
                outs_pi[tag] = outs
            print(json.dumps(st, indent=2), flush=True)

    dab = np.abs(outs_pi["B"] - outs_pi["A"])
    report["results"]["B_vs_A_on_this_pi"] = {"max_abs_diff": float(dab.max()),
                                              "steps_diff_over_1e-4": int((dab.max(axis=2) > 1e-4).sum())}
    print("\nB vs A outputs on this Pi:", json.dumps(report["results"]["B_vs_A_on_this_pi"]), flush=True)

    torch.set_num_threads(1)
    for tag in ("A", "B"):
        policy = load(f"policy_{tag}.pt")
        print(f"\n[{tag}] paced 50 Hz loop, threads=1 (takes about 2 minutes) ...", flush=True)
        compute, jitter, misses = run_paced(policy, X)
        pst = stats(compute)
        pst["wakeup_jitter"] = stats(jitter)
        pst["deadline_misses"] = misses
        pst["temp_millideg_c_after"] = temp_c()
        report["results"][f"{tag}_paced_50hz_threads1"] = pst
        np.save(f"results/times_{tag}_paced_compute.npy", np.asarray(compute, np.int64))
        np.save(f"results/times_{tag}_paced_jitter.npy", np.asarray(jitter, np.int64))
        print(json.dumps(pst, indent=2), flush=True)

    report["system_after"] = {"temp_millideg_c": temp_c(), "throttled": sh("vcgencmd get_throttled 2>/dev/null"),
                              "cur_freq_khz": sh("cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
                              "loadavg": sh("cat /proc/loadavg")}
    with open("results/report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nDONE. Send back the whole results/ folder (report.json, the .npy files and run_log.txt).")


if __name__ == "__main__":
    main()
