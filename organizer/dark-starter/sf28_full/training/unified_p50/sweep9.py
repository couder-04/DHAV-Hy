#!/usr/bin/env python3
"""Quick gate for the smooth 9+ policy (mirrored P50 legs, organisers' 0.5 ms physics, CPU only).

usage: sweep9.py POLICY.pt [--workers 3] [--seeds 0] [--out file.json]
       sweep9.py --export CKPT OUT_DIR   (export a training checkpoint to TorchScript first)
Prints one line per case: term, mean/peak vx, vy/wz achieved, roll rms/max (deg), hip speed rms, y drift.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
sys.path.insert(0, str(D.parent))


def cases(policy: str, seeds: list[int]) -> list[dict]:
    out = []
    jit = {"jit": 0.005}
    for sd in seeds:
        for v in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10.5):
            out.append(dict(name=f"cruise_{v:g}", mode="cruise", vx_cmd=float(v), total_s=9.0, ss_start=4.0))
        out += [
            dict(name="stand_0", mode="cruise", vx_cmd=0.0, total_s=8.0, ss_start=2.0, driver="none"),
            dict(name="turn_v0_w0.5", mode="cruise", vx_cmd=0.0, wz_cmd=0.5, total_s=8.0, ss_start=3.0),
            dict(name="turn_v3_w0.5", mode="cruise", vx_cmd=3.0, wz_cmd=0.5, total_s=8.0, ss_start=3.0),
            dict(name="turn_v7_w0.4", mode="cruise", vx_cmd=7.0, wz_cmd=0.4, total_s=8.0, ss_start=3.0),
            dict(name="strafe_v0_y0.4", mode="cruise", vx_cmd=0.0, vy_cmd=0.4, total_s=8.0, ss_start=3.0, driver="none"),
            dict(name="strafe_v3_y0.4", mode="cruise", vx_cmd=3.0, vy_cmd=0.4, total_s=8.0, ss_start=3.0, driver="none"),
            dict(name="push_v3", mode="cruise", vx_cmd=3.0, total_s=9.0, ss_start=3.0,
                 pert={"pushes": [(5.0, (0.0, 250.0, 0.0), 0.10)]}),
            dict(name="push_v6", mode="cruise", vx_cmd=6.0, total_s=9.0, ss_start=3.0,
                 pert={"pushes": [(5.0, (0.0, -250.0, 0.0), 0.10)]}),
            dict(name="push_v9", mode="cruise", vx_cmd=10.5, total_s=9.0, ss_start=3.0,
                 pert={"pushes": [(6.0, (0.0, 250.0, 0.0), 0.10)]}),
            dict(name="dash100_stop", mode="dash", vx_cmd=10.5, total_s=30.0, ss_start=3.0, stop_s=5.0),
            dict(name="ood_delay10_dash", mode="dash", vx_cmd=10.5, total_s=30.0, ss_start=3.0, stop_s=5.0,
                 pert={"delay_ms": 10.0, "noise": True}),
            dict(name="ood_delay20_dash", mode="dash", vx_cmd=10.5, total_s=30.0, ss_start=3.0, stop_s=5.0,
                 pert={"delay_ms": 20.0, "noise": True}),
            dict(name="ood_mu05_dash", mode="dash", vx_cmd=10.5, total_s=30.0, ss_start=3.0, stop_s=5.0,
                 pert={"ground": {"kind": "flat_patch", "mu": 0.5}}),
            dict(name="ood_mu035_dash", mode="dash", vx_cmd=10.5, total_s=30.0, ss_start=3.0, stop_s=5.0,
                 pert={"ground": {"kind": "flat_patch", "mu": 0.35}}),
            dict(name="ood_push9_delay10", mode="cruise", vx_cmd=10.5, total_s=9.0, ss_start=3.0,
                 pert={"pushes": [(6.0, (0.0, 250.0, 0.0), 0.10)], "delay_ms": 10.0, "noise": True}),
        ]
        for c in out:
            c.setdefault("seed", sd)
    for c in out:
        c["policy"] = policy
        c["suite"] = "sm9"
        c.setdefault("stand_s", 1.0)
        p = dict(jit)
        p.update(c.get("pert", {}))
        c["pert"] = p
    return out


def _run(c):
    os.nice(10)
    import eval_ood as EO
    try:
        return EO.run_case(c)
    except Exception as e:  # keep the sweep going
        return {"name": c["name"], "term": f"error {e!r}"[:80], "failed": True}


def fmt(r: dict) -> str:
    g = lambda k, f="{:.2f}": (f.format(r[k]) if r.get(k) is not None else "-")
    return (f"{r['name']:<16} {r.get('term',''):<10} vx {g('vx_mean')}/{g('vx_peak')} vy {g('vy_mean')} wz {g('wz_mean')} "
            f"roll {g('roll_rms','{:.1f}')}/{g('roll_max','{:.1f}')} rr {g('rr_rms','{:.1f}')} ay {g('ay_rms')} "
            f"l_roll {g('l_roll_max','{:.1f}')} l_pitch {g('l_pitch_max','{:.1f}')} "
            f"wz_err {g('wz_err')} vy_err {g('vy_err')} dqH {g('dqH')} y {g('y_max')} "
            f"t100 {g('t100')} stop {g('stop_dist')}")


def export_cpg(ck, out_dir, deploy):
    import shutil
    import torch
    from torch import nn
    import cpg9
    sd = ck["actor_state_dict"]
    mlp = nn.Sequential(nn.Linear(360, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                        nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 16))
    mlp.load_state_dict({k[len("mlp.mlp."):]: v for k, v in sd.items() if k.startswith("mlp.mlp.")}, strict=True)
    core = cpg9.CPGResidual(mlp)
    core.ff.data.copy_(sd["mlp.ff"])
    dep = cpg9.DeployCPG(core).eval()
    sc = torch.jit.script(dep)
    os.makedirs(out_dir, exist_ok=True)
    sc.save(os.path.join(out_dir, "final.pt"))
    shutil.copy(deploy, os.path.join(out_dir, "deploy.yaml"))
    # parity: scripted vs eager over a short sequence
    e = cpg9.DeployCPG(cpg9.CPGResidual(mlp)).eval(); e.core.ff.data.copy_(sd["mlp.ff"])
    r = torch.jit.load(os.path.join(out_dir, "final.pt"))
    torch.manual_seed(0); diff = 0.0
    with torch.no_grad():
        for t in range(30):
            x = torch.randn(1, 360) * 0.2; x[0, 15] = 6.0
            diff = max(diff, float((e(x) - r(x)).abs().max()))
    print(f"[ok] cpg export {out_dir} parity {diff:.2e} ff_norm {float(sd['mlp.ff'].norm()):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy", nargs="?")
    ap.add_argument("--export", nargs=2, metavar=("CKPT", "OUT_DIR"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seeds", type=str, default="0")
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--out", type=str, default="")
    a = ap.parse_args()
    if a.export:
        import train_sprint_p50 as SP
        deploy = str(D / "exports" / "sprint_p50_s2" / "deploy.yaml")
        import torch
        ck = torch.load(a.export[0], map_location="cpu", weights_only=False)
        if "mlp.ff" in ck["actor_state_dict"]:
            export_cpg(ck, a.export[1], deploy)
        else:
            SP._export_plain_mlp(a.export[0], a.export[1], deploy)
        if not a.policy:
            return
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cs = cases(os.path.abspath(a.policy), [int(s) for s in a.seeds.split(",")])
    if a.only:
        keep = a.only.split(",")
        cs = [c for c in cs if any(c["name"].startswith(k) for k in keep)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        res = []
        for r in pool.imap_unordered(_run, cs, chunksize=1):
            res.append(r)
            print(fmt(r), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
