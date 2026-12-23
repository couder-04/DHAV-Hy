"""Fall and speed summary of one collect folder (numpy only, no simulation): run after a collect job.
    python mech/falls_summary.py OUT_DIR SECONDS_TAKEN WORKERS
An episode counts as fallen at its first bad step (fall flag, or blow-up), as dataset.py cuts it."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dataset as DS  # noqa: E402

out, secs, workers = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
meta = json.load(open(Path(out) / "collect.json"))
duration, drivers = meta["args"]["duration"], [Path(d).name for d in meta["drivers"]]
d = DS.load([out])
wcol = {n: i for i, n in enumerate(d.world_names)}
world_of = {int(e): r for e, r in zip(d.world_epi, d.worlds)}
rows = []
for a, b in DS.episode_slices(d.epi):
    bad = np.flatnonzero(DS._bad(d.truth[a:b]))
    w = world_of[int(d.epi[a])]
    rows.append((int(w[wcol["driver"]]), int(w[wcol["k_hard"]]) if "k_hard" in wcol else -1, bool(len(bad)),
                 float(d.t[a + bad[0]] if len(bad) else d.t[b - 1]), (bad[0] if len(bad) else b - a)))
rows = np.array(rows, dtype=float)
n, asked = len(rows), meta["args"]["episodes"]
fell = rows[:, 2] > 0
print(f"episodes saved {n} of {asked} asked ({asked - n} dropped)")
print(f"time {secs:.0f} s on {workers} workers: {n / secs * 60:.1f} episodes/min, "
      f"{n / secs * 60 / workers:.2f} per worker per min ({duration:.0f} s episodes)")
print(f"fell {fell.sum():.0f}/{n} = {fell.mean():.1%}; time to fall median {np.median(rows[fell, 3]) if fell.any() else 0:.1f} s; "
      f"usable steps {rows[:, 4].sum() / max(len(d.t), 1):.1%} of recorded")
print("by driver:  " + "  ".join(f"{drivers[i]} {fell[rows[:, 0] == i].sum():.0f}/{(rows[:, 0] == i).sum()}"
                                 for i in range(len(drivers))))
for lo, hi in ((0, 4), (5, 8), (9, 12), (13, 16)):
    m = (rows[:, 1] >= lo) & (rows[:, 1] <= hi)
    print(f"k_hard {lo:2d}-{hi:2d}: fell {fell[m].sum():.0f}/{m.sum()}" + (f" = {fell[m].mean():.0%}" if m.any() else ""))
# per-episode causes from the part json files (collect.py 24 Nov): tilt, low clearance, MuJoCo warnings, short rollout
import glob  # noqa: E402
eps = [e for p in glob.glob(f"{out}/part_*.json") for e in json.load(open(p))["episodes"]]
done = [e for e in eps if "error" not in e and "t_tilt" in e]     # older parts have no cause fields
if done:
    tilt = sum(e["t_tilt"] is not None for e in done)
    low_only = sum(e["t_tilt"] is None and e["t_low_clearance"] is not None for e in done)
    warned = sum(any(v > 0 for v in e["mj_warnings"].values()) for e in done)
    short = sum(e["ticks"] < 0.95 * e["ticks_expected"] for e in done)
    print(f"causes: tilt > 1 rad {tilt}, low clearance only {low_only}, MuJoCo warnings {warned}, "
          f"short rollout {short}, errors/timeouts {sum('error' in e for e in eps)}  ({len(done)} of {len(eps)} with cause fields)")
