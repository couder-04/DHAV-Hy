"""Push-strength scan (reset on). usage: push_scan.py <policy> <out.json> [workers]"""
import sys, os, json
from concurrent.futures import ProcessPoolExecutor
import copykit.probes as P
from copykit import orgsim
pol=os.path.abspath(sys.argv[1]); out=sys.argv[2]; nw=int(sys.argv[3]) if len(sys.argv)>3 else 10
def run(job):
    orgsim_rt=P._H["rt"]
    if hasattr(orgsim_rt.policy,"reset"): orgsim_rt.policy.reset()
    r=P.run(job); r["tag"]=job["tag"]; return r
J=[]
for pl in (False,True):
    for d,name in (((0,1,0),"left"),((0,-1,0),"right"),((1,0,0),"fwd"),((-1,0,0),"back")):
        for F in (150,200,250,300,400):
            J.append(dict(test=f"push_stand_{name}_{F}",tag=("stand",name,F,pl),seed=0,payload=pl,segs=[(13.2,0,0,"stand")],pushes=[(10.0,(F*d[0],F*d[1],0.0),0.2)]))
for v in (3.0,5.5):
    for d,name in (((0,1,0),"left"),((0,-1,0),"right"),((1,0,0),"fwd"),((-1,0,0),"back")):
        for F in (100,200,300):
            J.append(dict(test=f"push_run{v}_{name}_{F}",tag=("run%.1f"%v,name,F,False),seed=0,payload=False,
                          segs=[(0.1,0,0,"stand"),(3.0,v/2,0,"ramp"),(6.0,v,0,"hold"),(4.0,v,0,"after")],pushes=[(7.0,(F*d[0],F*d[1],0.0),0.2)]))
with ProcessPoolExecutor(max_workers=nw,initializer=P._init,initargs=(pol,)) as ex: rows=list(ex.map(run,J,chunksize=1))
json.dump([{"tag":r["tag"],"fell":r["fell"],"pitch":r["peak_pitch_deg"],"term":r["term"]} for r in rows],open(out,"w"))
import collections
t=collections.defaultdict(list)
for r in rows: t[(r["tag"][0],r["tag"][1],r["tag"][3])].append((r["tag"][2],"FALL" if r["fell"] else f"ok{r['peak_pitch_deg']:.0f}"))
for k,v in t.items(): print(k,v)
