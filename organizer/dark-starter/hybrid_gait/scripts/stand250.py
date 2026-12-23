"""Standing 250 N x 0.1 s pushes: single in 4 directions (empty + 10 kg at 12 random COM shifts) and 4-in-a-row. usage: stand250.py <policy>"""
import sys, os, json, numpy as np, collections
from concurrent.futures import ProcessPoolExecutor
import copykit.probes as P
pol = os.path.abspath(sys.argv[1])
def run(job):
    rt = P._H["rt"]
    if hasattr(rt.policy, "reset"): rt.policy.reset()
    r = P.run(job); r["tag"] = job["tag"]; return r
D = {"left": (0, 1, 0), "right": (0, -1, 0), "fwd": (1, 0, 0), "back": (-1, 0, 0)}
J = []
for k in range(13):                       # k = 0 empty, 1..12 loaded with a random COM shift (as the gate course draws it)
    rng = np.random.default_rng(900 + k); pos = (float(rng.uniform(-0.07, 0.07)), float(rng.uniform(-0.07, 0.07)), float(0.07 + rng.uniform(0, 0.14)))
    for name, d in D.items():
        J.append(dict(test="s", tag=("single", name, k), seed=0, payload=k > 0, payload_pos=pos, segs=[(13.2, 0, 0, "stand")], pushes=[(10.0, (250*d[0], 250*d[1], 0.0), 0.1)]))
    J.append(dict(test="s", tag=("four", "lr", k), seed=0, payload=k > 0, payload_pos=pos, segs=[(13.0, 0, 0, "stand")],
                  pushes=[(2.0, (0, 250, 0), 0.1), (4.5, (0, -250, 0), 0.1), (7.0, (0, 250, 0), 0.1), (9.5, (0, -250, 0), 0.1)]))
    J.append(dict(test="s", tag=("four", "fb", k), seed=0, payload=k > 0, payload_pos=pos, segs=[(13.0, 0, 0, "stand")],
                  pushes=[(2.0, (250, 0, 0), 0.1), (4.5, (-250, 0, 0), 0.1), (7.0, (250, 0, 0), 0.1), (9.5, (-250, 0, 0), 0.1)]))
with ProcessPoolExecutor(max_workers=12, initializer=P._init, initargs=(pol,)) as ex: rows = list(ex.map(run, J, chunksize=1))
t = collections.defaultdict(lambda: [0, 0, 0.0])
for r in rows:
    key = (r["tag"][0], r["tag"][1], "loaded" if r["tag"][2] else "empty"); t[key][0] += 1; t[key][1] += int(r["fell"]); t[key][2] = max(t[key][2], r["peak_pitch_deg"])
for key, v in sorted(t.items()): print("SUM", key, "runs", v[0], "falls", v[1], "max pitch %.0f" % v[2])
print("TOTAL runs", len(rows), "falls", sum(r["fell"] for r in rows))
for r in rows:
    if r["fell"]: print("FALL", r["tag"], r["term"], "pitch %.0f" % r["peak_pitch_deg"])
