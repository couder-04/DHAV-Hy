#!/usr/bin/env python3
"""Approximate PDF dash and turning checks for one policy."""
from __future__ import annotations
import argparse, csv, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, mujoco
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_policy_dhav1w as E
import sim2sim_mujoco_dhav1w as drv
import _scene_builder as sb
from _scene_load import load_model
from _contacts import ContactProbe

def model_for(payload=0.0):
    return load_model(str(sb.resolve_scene('flat')), payload, 0.14)

def run(rt, cmd, duration, payload=0.0, transient=1.0):
    m=model_for(payload); d=mujoco.MjData(m); idx=E.index_model(m)
    probe=ContactProbe(m, drv.FOOT_GEOM_NAMES, None)
    log=E.rollout(m,d,rt,idx,cmd,duration,probe=probe,spawn_dz=0.0)
    s=E.summarize(log,cmd,idx.mass,idx.wheel_radius,rt.policy_dt,transient,
                  spawn_yaw=0.0,cmd_pose=(rt.cmd_pose if rt.has_pose_cmd else None),
                  nominal_height=0.44049)
    px=np.asarray(log['px']); py=np.asarray(log['py']); t=np.asarray(log['t'])
    dist=np.hypot(px-px[0],py-py[0])
    hit=np.nonzero(dist>=100.0)[0]
    s['time_100m_s']=float(t[hit[0]]) if hit.size else float('nan')
    s['dist_m']=float(dist[-1])
    s['lateral_drift_m']=float(abs(py[-1]-py[0]))
    return s

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--policy',required=True); ap.add_argument('--out',required=True)
    ap.add_argument('--vmax',type=float,default=3.0); ap.add_argument('--turn-vx',type=float,default=2.32)
    args=ap.parse_args()
    rt=E.build_runtime(Path(args.policy).stem,args.policy,None,False,cmd_pose=None,
                       actuator_args=SimpleNamespace(actuator_model='p50',actuator_report=False))
    rt.spawn_yaw=0.0
    rows=[]
    for payload in (0.0,10.0):
        s=run(rt,(args.vmax,0,0),50.0,payload)
        s.update(case='dash',payload_kg=payload,cmd_vx=args.vmax,cmd_wz=0.0)
        rows.append(s); print('dash',payload,s.get('dist_m'),s.get('time_100m_s'),s.get('fell'),s.get('vx_mean'))
    for wz in (0.5,1.0,1.5):
        s=run(rt,(args.turn_vx,0,wz),20.0,0.0)
        s.update(case='turn',payload_kg=0.0,cmd_vx=args.turn_vx,cmd_wz=wz)
        rows.append(s); print('turn',wz,s.get('yaw_err_rms'),s.get('fell'),s.get('vx_mean'))
    cols=sorted({k for r in rows for k in r})
    out=Path(args.out); out.parent.mkdir(parents=True,exist_ok=True)
    with open(out,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(rows)
    print('wrote',out)

if __name__=='__main__': main()
