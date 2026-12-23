import sys, os, numpy as np
from concurrent.futures import ProcessPoolExecutor
import copykit.gate_course as G
import copykit.probes as P
pol = os.path.abspath(sys.argv[1])
def one(job):
    log = P._simulate_org(job); s = log.steps
    t = np.asarray(s["t"]); v = np.asarray(s["true_lin_vel_b"])[:, 0]; tp = job["pushes"][0][0]; ip = min(np.searchsorted(t, tp), len(t) - 1)
    a = P.analyse(job, log)
    # speed profile before the push
    prof = [round(float(v[min(np.searchsorted(t, x), len(t) - 1)]), 1) for x in (2, 3, 4, 5)]
    return (job["seed"], "loaded" if job["payload"] else "empty", int(np.sign(job["pushes"][0][1][1])), round(float(v[ip]), 2), prof, a["term"], int(a["fell"]))
if __name__ == "__main__":
    G.GATE_SEED0 = 300
    J = [j for j in G.jobs(40, vx=6.0) if j["test"] == "G_gate"]
    with ProcessPoolExecutor(max_workers=8, initializer=P._init, initargs=(pol,)) as ex:
        R = list(ex.map(one, J))
    for r in R: print("ROW", *r)
    for kind in ("loaded", "empty"):
        sel = [r for r in R if r[1] == kind]; fell = [r for r in sel if r[6]]; ok = [r for r in sel if not r[6]]
        print(kind, "n", len(sel), "falls", len(fell), "| v at push: falls", [r[3] for r in fell], "| survivors mean %.2f min %.2f max %.2f" % (np.mean([r[3] for r in ok]), min(r[3] for r in ok), max(r[3] for r in ok)))
