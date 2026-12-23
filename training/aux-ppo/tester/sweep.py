"""Robustness sweep in the true-cylinder tester: lanes, grass, low friction, payload+COM, pushes, yaw.

    cd tester && python sweep.py ../release/stageA/final.pt      (~3.5 min, CPU)
"""
import sys, numpy as np, mujoco
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arena import LANES, SPAWN_X, build_arena
from controller import PolicyController
pol = sys.argv[1]
A = build_arena(); m = A.model; d = mujoco.MjData(m); c = PolicyController(m, pol)
wg = c.wheel_geoms; wd = c.dadr[[3,7,11,15]]
base_mass = m.body_mass[c.base_id]; ipos0 = m.body_ipos[c.base_id].copy()
def run(lane, vx, mu=1.0, sol=0.02, crr=0.0, pay=0.0, com=(0,0,0), push=None, yaw=0.0, secs=12.0):
    m.body_mass[c.base_id] = base_mass + pay; m.body_ipos[c.base_id] = ipos0 + np.array(com); mujoco.mj_setConst(m, d)
    for g in wg: m.geom_friction[g,0] = mu; m.geom_solref[g,0] = sol
    c.spawn(d, SPAWN_X, LANES[lane]); c.cmd = np.array([vx,0,yaw]); vs=[]; fell=False; ps=0
    for i in range(int(secs/m.opt.timestep)):
        if i % c.decimation == 0:
            rot,_,lin = c.base_state(d)
            if d.time>=3: vs.append(lin[0])
            if rot[2,2] < np.cos(np.radians(70)): fell=True; break
            c.policy_tick(d)
        if push and abs(d.time-push[0])<m.opt.timestep/2: ps=int(0.1/m.opt.timestep)
        if ps>0:
            d.xfrc_applied[c.base_id,:3] = c.base_state(d)[0] @ np.array(push[1]); ps-=1
        else: d.xfrc_applied[c.base_id,:3]=0
        d.qfrc_applied[wd]=0
        if crr>0:
            n=np.zeros(4); f=np.zeros(6)
            for k in range(d.ncon):
                cc=d.contact[k]
                for j,g in enumerate(wg):
                    if cc.geom1==g or cc.geom2==g: mujoco.mj_contactForce(m,d,k,f); n[j]+=abs(f[0])
            d.qfrc_applied[wd] = -crr*0.086*n*np.tanh(d.qvel[wd])
        c.apply_torques(d); mujoco.mj_step(m,d)
    return ("FELL@%.1fs"%d.time if fell else "%.2f"%np.mean(vs))
print("== lanes, ideal ground ==")
for lane in LANES:
    print(f"{lane:6s}", {v: run(lane, v) for v in (2.0, 3.0, 3.4)}, flush=True)
print("== grass (mu .4, sol .04, crr .06) ==")
for lane in ("flat","field","slope"):
    print(f"{lane:6s}", {v: run(lane, v, .4, .04, .06) for v in (2.0, 3.0)}, flush=True)
print("== low friction mu .3 ==")
print({v: run("flat", v, .3) for v in (1.0, 2.0, 3.0)}, flush=True)
print("== payload 10 kg, COM (+.07,+.07,+.14) ==")
print({(l,v): run(l, v, pay=10, com=(.07,.07,.14)) for l in ("flat","field") for v in (2.0,3.0)}, flush=True)
print("== 250N push 0.1s at t=5 (left/right/fwd/back), 2 m/s, mu .5 ==")
for nm,f in (("left",(0,250,0)),("right",(0,-250,0)),("fwd",(250,0,0)),("back",(-250,0,0))):
    print(nm, run("flat", 2.0, .5, push=(5.0,f), secs=10), flush=True)
print("== yaw 1.5 rad/s at 2 m/s ==")
print(run("flat",2.0,yaw=1.5), run("flat",2.0,mu=.5,yaw=1.5))
