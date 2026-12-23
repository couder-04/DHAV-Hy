"""Time beta6 policies on the Raspberry Pi. Needs only torch (and pyyaml).
Usage: python3 rpi_bench.py [final.pt] [final_fast.pt]
Limit: p99 must be well under 20 ms; every ms of compute adds control delay (keep total extra delay <= ~5 ms)."""
import sys, time, torch, yaml, os
torch.set_num_threads(1)
here = os.path.dirname(os.path.abspath(__file__))
cfg = yaml.safe_load(open(os.path.join(here, "deploy.yaml")))
paths = sys.argv[1:] or [os.path.join(here, p) for p in ("final.pt", "final_fast.pt") if os.path.exists(os.path.join(here, p))]
for p in paths:
    m = torch.jit.load(p); m.eval()
    n = int(getattr(m, "history", 25)) * int(cfg["num_one_step_obs"])
    torch.manual_seed(0); X = [torch.randn(1, n) * 0.3 for _ in range(1200)]
    ts = []
    with torch.no_grad():
        for x in X:
            t = time.perf_counter(); m(x); ts.append(time.perf_counter() - t)
    ts = sorted(ts[200:])
    print(f"{os.path.basename(p)}: mean {1e3*sum(ts)/len(ts):.2f} ms  p99 {1e3*ts[int(.99*len(ts))]:.2f} ms  max {1e3*ts[-1]:.2f} ms")
