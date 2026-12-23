import sys, numpy as np
from copykit import orgsim
rt=orgsim.load_policy(sys.argv[1]); pol=rt.policy
for pl in (False,True):
    job=dict(test="F",seed=0,payload=pl,dash=False,driver=False,segs=[(1.0,0,0,"stand"),(30.0,7.0,0,"go")])
    pol.reset()
    log=orgsim.run_job(rt,job); s=log.steps
    t=np.asarray(s["t"]); rpy=np.asarray(s["true_rpy"])
    print("10kg" if pl else "0kg", "final psi(deg)=%.2f psi_i=%.3f true yaw end(deg)=%.2f at t=%.1f"%(np.degrees(float(pol.psi[0])),float(pol.psi_i[0]),np.degrees(rpy[-1,2]),t[-1]),
          "yaw at t1/t2: %.2f %.2f"%tuple(np.degrees(rpy[np.searchsorted(t,x),2]) for x in (1.0,2.0)))
