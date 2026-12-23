import sys, numpy as np
from copykit import orgsim
rt=orgsim.load_policy(sys.argv[1]); pol=rt.policy
job=dict(test="F",seed=0,payload=False,dash=False,driver=False,segs=[(1.0,0,0,"stand"),(30.0,7.0,0,"go")])
pol.reset()
# sample the hold's estimate during the rollout by wrapping forward
rows=[]; orig=pol.forward
class W:
    def __init__(s,p): s.p=p
    def __call__(s,o):
        y=s.p(o); rows.append(float(s.p.psi[0])); return y
    def __getattr__(s,k): return getattr(s.p,k)
rt.policy=W(pol)
log=orgsim.run_job(rt,job); st=log.steps
t=np.asarray(st["t"]); rpy=np.asarray(st["true_rpy"]); n=min(len(rows),len(t))
print("t, psi_est(deg), true_yaw(deg)")
for tt in (1,2,3,4,6,8,10,14,18,24,30):
    i=min(np.searchsorted(t,tt),n-1); print(tt, "%.2f"%np.degrees(rows[i]), "%.2f"%np.degrees(rpy[i,2]))
