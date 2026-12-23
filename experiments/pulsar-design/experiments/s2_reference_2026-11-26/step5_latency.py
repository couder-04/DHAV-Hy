"""Time one streaming tick of each screen network on this CPU, batch 1, one thread (design session, 26 Nov 2026).

Loads each arm's seed-0 checkpoint, feeds 600 ticks of random channels through reset(1) + step() and reports the
median and 99th-percentile time per tick, the weight count and the state size. Random inputs give the same work
per tick as real frames for these networks. Analysis only; writes out/step5_latency.csv.
"""

import csv
import time
from pathlib import Path

import numpy as np
import torch

from deep.s2 import networks

RUNS_DIR = Path.home() / "InterIIT26" / "data_s2" / "screen_812102" / "runs"
OUT_FILE = Path(__file__).resolve().parent / "out" / "step5_latency.csv"
ARMS = ["mlp5", "h1", "tcn", "tok", "mtgru", "mtgru_spread", "lru", "lru_wide", "tcn_store", "attn_full"]
TICK_COUNT = 600


def load_network(arm: str) -> tuple[torch.nn.Module, int]:
    """Return the seed-0 network in eval mode and its input channel count."""
    record = torch.load(RUNS_DIR / f"{arm}_s0" / "checkpoint" / "final.pt", map_location="cpu")
    config = networks.GuesserConfig.from_dict(record["cfg"])
    model = networks.H1Sequence(config, 0) if record["arch"] == "h1" else networks.build(config, 0)
    model.load_state_dict(record["state_dict"], strict=True)
    model.eval()
    return model, len(record["inputs"])


def time_ticks(model: torch.nn.Module, channel_count: int) -> np.ndarray:
    """Return the wall time of each of TICK_COUNT streaming steps in milliseconds."""
    generator = torch.Generator().manual_seed(0)
    frames = torch.randn(TICK_COUNT, 1, channel_count, generator=generator)
    tick_ms = np.zeros(TICK_COUNT)
    with torch.no_grad():
        model.reset(1)
        for tick in range(TICK_COUNT):
            start = time.perf_counter()
            model.step(frames[tick])
            tick_ms[tick] = 1000 * (time.perf_counter() - start)
    return tick_ms


def main() -> None:
    """Time every arm and write the table."""
    torch.set_num_threads(1)
    rows = []
    for arm in ARMS:
        model, channel_count = load_network(arm)
        weight_count = sum(parameter.numel() for parameter in model.parameters())
        try:
            tick_ms = time_ticks(model, channel_count)
        except (RuntimeError, NotImplementedError, AttributeError, TypeError) as error:
            rows.append([arm, weight_count, "", "", "", f"no step: {error}"[:80]])
            print(arm, "no streaming step:", error)
            continue
        late_ms = tick_ms[-100:]
        rows.append([arm, weight_count, f"{np.median(tick_ms):.3f}", f"{np.percentile(tick_ms, 99):.3f}",
                     f"{np.median(late_ms):.3f}", ""])
        print(f"{arm:13s} weights {weight_count:7d}  median {np.median(tick_ms):6.3f} ms  "
              f"p99 {np.percentile(tick_ms, 99):6.3f} ms  last-100 median {np.median(late_ms):6.3f} ms")
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUT_FILE.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "weights", "median_ms", "p99_ms", "last100_median_ms", "note"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
