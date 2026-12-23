"""Check collect folders before they go to training (numpy only, no simulation).
    python mech/validate.py DIR [DIR ...] [--count N]
Fails (exit 1) on: an npz without its json, wrong array shapes, frames out of order or with an unknown episode,
episodes saved twice, the same world seed in two episodes (duplicate worlds across jobs), a different driver list
or truth list between folders, or fewer episodes than --count. Prints the fall causes and drops per folder."""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import targets as TG  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--count", type=int, default=0, help="episodes expected in total (0 = no check)")
a = ap.parse_args()
bad, seeds, total, ref = [], {}, 0, None
for d in a.dirs:
    meta = json.load(open(Path(d) / "collect.json"))
    sig = (tuple(Path(x).name for x in meta["drivers"]), tuple(meta["truth_names"]), meta["args"]["duration"],
           meta["args"]["cmd_mode"], meta["args"]["budget"], meta["args"]["delays_always"], meta["args"]["actuator"])
    ref = ref or sig
    if sig != ref:
        bad.append(f"{d}: settings differ from {a.dirs[0]}: {sig} vs {ref}")
    if meta["truth_names"] != TG.NAMES:
        bad.append(f"{d}: truth columns differ from targets.py")
    saved, dropped, timeouts = set(), 0, 0
    for p in sorted(glob.glob(f"{d}/part_*.npz")):
        j = Path(p).with_suffix(".json")
        if not j.exists():
            bad.append(f"{p}: no json")
            continue
        eps = json.load(open(j))["episodes"]
        ok_ids = {e["episode"] for e in eps if "error" not in e}
        z = np.load(p)
        n = len(z["t"])
        want = {"seen": (n, 60), "clean": (n, 60), "sent": (n, 16), "truth": (n, len(TG.NAMES)), "epi": (n,)}
        for k, shape in want.items():
            if z[k].shape != shape:
                bad.append(f"{p}: {k} shape {z[k].shape}, want {shape}")
        ids = set(np.unique(z["epi"]).tolist())
        if ids - ok_ids:
            bad.append(f"{p}: frames for episodes not in its json: {sorted(ids - ok_ids)[:5]}")
        for e in np.unique(z["epi"]):
            t = z["t"][z["epi"] == e]
            if (np.diff(t) <= 0).any():
                bad.append(f"{p}: episode {e} frames out of order")
        if saved & ids:
            bad.append(f"{p}: episodes saved twice: {sorted(saved & ids)[:5]}")
        saved |= ids
    for j in sorted(glob.glob(f"{d}/part_*.json")):
        for e in json.load(open(j))["episodes"]:
            if "error" in e:
                dropped += 1
                timeouts += "EpisodeTimeout" in e["error"]
            elif "seed" in e:
                if e["seed"] in seeds:
                    bad.append(f"{d}: world seed {e['seed']} also in {seeds[e['seed']]} (duplicate world)")
                seeds[e["seed"]] = f"{d}#{e['episode']}"
    total += len(saved)
    print(f"{d}: {len(saved)} episodes saved, {dropped} dropped ({timeouts} timeouts), asked {meta['args']['episodes']}")
if a.count and total < a.count:
    bad.append(f"only {total} episodes, expected {a.count}")
print(f"total {total} episodes in {len(a.dirs)} folders, {len(seeds)} distinct world seeds")
for b in bad[:40]:
    print("FAIL", b)
print("VALID" if not bad else f"INVALID ({len(bad)} problems)")
sys.exit(1 if bad else 0)
