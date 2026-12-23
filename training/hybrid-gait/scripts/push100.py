"""100 N / 120 N push battery, reset on. usage: push100.py <policy> <out.json>"""
import sys, os, json, collections
from concurrent.futures import ProcessPoolExecutor
import copykit.probes as P
pol = os.path.abspath(sys.argv[1]); out = sys.argv[2]
def run(job):
    rt = P._H["rt"]
    if hasattr(rt.policy, "reset"): rt.policy.reset()
    r = P.run(job); r["tag"] = job["tag"]; return r
J = []
D = {"left": (0, 1, 0), "right": (0, -1, 0), "fwd": (1, 0, 0), "back": (-1, 0, 0)}
for pl in (False, True):
  for dur in (0.1, 0.2, 0.5):
    for F in (100, 120):
      for name, d in D.items():
        J.append(dict(test="p", tag=("stand", name, F, dur, pl), seed=0, payload=pl, segs=[(13.2, 0, 0, "stand")], pushes=[(10.0, (F*d[0], F*d[1], 0.0), dur)]))
        for v in (3.0, 5.5):
            J.append(dict(test="p", tag=(f"run{v}", name, F, dur, pl), seed=0, payload=pl,
                          segs=[(0.1, 0, 0, "stand"), (3.0, v/2, 0, "ramp"), (6.0, v, 0, "hold"), (4.0, v, 0, "after")], pushes=[(7.0, (F*d[0], F*d[1], 0.0), dur)]))
with ProcessPoolExecutor(max_workers=12, initializer=P._init, initargs=(pol,)) as ex: rows = list(ex.map(run, J, chunksize=1))
json.dump([{"tag": r["tag"], "fell": r["fell"], "pitch": r["peak_pitch_deg"], "term": r["term"], "vx": r.get("vx_ach")} for r in rows], open(out, "w"))
print("total", len(rows), "falls", sum(r["fell"] for r in rows), "max pitch %.0f" % max(r["peak_pitch_deg"] for r in rows))
t = collections.defaultdict(lambda: [0, 0, 0.0])
for r in rows:
    k = (r["tag"][0], "loaded" if r["tag"][4] else "empty"); t[k][0] += 1; t[k][1] += int(r["fell"]); t[k][2] = max(t[k][2], r["peak_pitch_deg"])
for k, v in sorted(t.items()): print("SUM", k, "runs", v[0], "falls", v[1], "max pitch %.0f" % v[2])
for r in rows:
    if r["fell"]: print("FALL", r["tag"], "pitch %.0f" % r["peak_pitch_deg"])
