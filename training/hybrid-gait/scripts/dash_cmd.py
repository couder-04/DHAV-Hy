"""Driven 100 m dash at a chosen raw command, N consecutive runs without reset. usage: dash_cmd.py <policy> <cmd> [n]"""
import sys, os, json
import copykit.probes as P
pol=os.path.abspath(sys.argv[1]); cmd=float(sys.argv[2]); n=int(sys.argv[3]) if len(sys.argv)>3 else 3
P._init(pol); out=[]
for s in range(n):
    for drv in ("suite","human"):
        r=P.run(dict(test="G_driven",seed=s,payload=False,dash=True,driver=drv,segs=[(1.0,0,0,"stand"),(30.0,cmd,0,"go"),(6.0,0,0,"stop")]))
        out.append((drv,r.get("t_100"),int(r["fell"]),int(r["lane_exit"]),round(r["peak_pitch_deg"]),r.get("stop_dist")))
print(os.path.basename(os.path.dirname(pol)),"cmd",cmd,[(d,None if t is None or t!=t else round(t,2),f,e,p) for d,t,f,e,p,_ in out],
      "stop",[round(x[5],2) if x[5]==x[5] and x[5] else None for x in out[:2]])
