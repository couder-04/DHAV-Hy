import sys, numpy as np
from copykit import orgsim
for name in sys.argv[1:]:
    rt=orgsim.load_policy(name)
    for pl in (False,True):
        job=dict(test="F_handsoff",seed=0,payload=pl,dash=False,driver=False,segs=[(1.0,0,0,"stand"),(30.0,7.0,0,"go")])
        rt.policy.reset() if hasattr(rt.policy,"reset") else None
        log=orgsim.run_job(rt,job); s=log.steps
        t=np.asarray(s["t"]); p=np.asarray(s["base_pos"]); rpy=np.asarray(s["true_rpy"])
        out=[]
        for tt in (1,2,3,4,6,8,12,18):
            i=min(np.searchsorted(t,tt),len(t)-1); out.append(f"t{tt}: x{p[i,0]:.0f} y{p[i,1]:.2f} yaw{np.degrees(rpy[i,2]):.1f}")
        print(name.split('/')[-3] if 'export' in name else name, "10kg" if pl else "0kg", " | ".join(out))
