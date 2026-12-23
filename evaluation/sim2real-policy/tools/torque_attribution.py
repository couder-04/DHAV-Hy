#!/usr/bin/env python3
"""Which motor causes each 'torque > 80 % of available for > 0.1 s' gate failure?

    python tools/torque_attribution.py <suite_dir> > results/<model>/torque_attribution.json
<suite_dir> = the envsuite output folder (contains results.json and logs/*.npz).
For every trial it finds the joints whose torque ratio stayed above 0.8 for more than 0.1 s, and groups them (wheel / calf / thigh / hip).
"""
import glob, json, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

def main(sd):
    sd = Path(sd); res = json.loads((sd / "results.json").read_text())
    out = defaultdict(lambda: defaultdict(list))
    for f in sorted(glob.glob(str(sd / "logs" / "*_s*.npz"))):
        m = re.match(r"(.*)_s(\d+)\.npz", Path(f).name); scn, seed = m.group(1), int(m.group(2))
        if scn not in res["scenarios"]: continue
        z = np.load(f, allow_pickle=True)
        names = json.loads(str(z["meta"]))["joint_names"]
        ti, t, r = z["trial_index"], z["t"], z["tau_ratio"]
        pts = res["scenarios"][scn]["points"]
        pts = pts[seed] if seed < len(pts) else pts[0]
        for k in np.unique(ti):
            idx = np.where(ti == k)[0]
            if len(idx) < 3: continue
            dt = float(np.median(np.diff(t[idx])))
            bad = []
            for j, n in enumerate(names):
                over = r[idx, j] > 0.8
                run = best = 0
                for o in over:
                    run = run + 1 if o else 0; best = max(best, run)
                if best * dt > 0.1: bad.append((n, round(best * dt, 2), round(float(r[idx, j].max()), 2)))
            if bad:
                trial = pts[k]["trial"] if k < len(pts) else str(k)
                out[scn][f"{trial}"].append(dict(seed=seed, joints=bad))
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main(sys.argv[1])
