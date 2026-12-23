"""Time a policy file on the robot's own computer (Raspberry Pi class). Needs only PyTorch (aarch64 wheel), no simulator.

    python3 pi_benchmark.py policy.pt [--steps 2000] [--threads 1]

Feeds a realistic observation stream (standing, then a ramp to full stick) through the stateful policy exactly as the
robot would (each output becomes the next step's last-action input) and prints median / p99 / max time per call.
Rule of thumb at 50 Hz (20 ms period): p99 must leave room for the rest of the loop and add little delay.
  p99 <= 10 ms  comfortable;  10-15 ms  usable, but measure the end-to-end latency (it adds to it);  > 15 ms  too slow.
Run it with the robot software running too (same CPU load), and with the CPU governor on "performance".
"""
import argparse
import time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    m = torch.jit.load(a.policy, map_location="cpu").eval()
    n_in = 600                                   # 10 frames x 60, term-major (merged_v3 and combined_v1)
    h = 10
    la = slice(410 + 9 * 16, 410 + 10 * 16)      # newest last-action frame
    x = torch.zeros(1, n_in)
    x[0, 6 * h:9 * h] = torch.tensor([0.0, 0.0, -1.0] * h)   # gravity
    ts = []
    with torch.no_grad():
        for k in range(a.steps):
            vx = 0.0 if k < 150 else min(8.0, (k - 150) * 0.04)       # 3 s standing, then ramp to full stick
            x[0, 0:3 * h] = torch.tensor([vx, 0.0, 0.0] * h)
            x[0, 30:60] = 0.01 * torch.randn(30)                    # gyro noise
            x[0, 250:410] = 0.02 * torch.randn(160)                 # joint velocity noise
            t0 = time.perf_counter()
            act = m(x)
            dt = time.perf_counter() - t0
            x[0, la] = act.reshape(-1)[:16]
            if k >= 50:                                              # skip warm-up / JIT profiling runs
                ts.append(dt)
    ts.sort()
    n = len(ts)
    print(f"{a.policy}: threads {a.threads}  median {ts[n // 2] * 1e3:.2f} ms  p99 {ts[int(n * 0.99)] * 1e3:.2f} ms  "
          f"max {ts[-1] * 1e3:.2f} ms  ({n} calls)")


if __name__ == "__main__":
    main()
