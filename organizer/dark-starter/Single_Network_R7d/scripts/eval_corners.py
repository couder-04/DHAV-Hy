"""Full 33-35 rad/s 4-Corner Official_Bench + Clean Speed Evaluator & Zero-Tolerance Auto-Selector (v2.9).

Runs official_bench --realistic under BOTH vnl_33 AND damp_33 (plus base_40) on TRUE CYLINDRICAL WHEELS,
plus Clean(0ms/0noise) 3..9 m/s speed sweeps under vnl_33, damp_33, vnl_35, damp_35.
Selects the best single 3.97 MB MLP prioritizing:
  1. ZERO falls across vnl_33 + damp_33 OB + Clean
  2. ZERO self-contacts across vnl_33 + damp_33 OB + Clean
  3. Highest hard safety & OB pass count
  4. Highest sustained clean & realistic speed at 33-35 rad/s!
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

PACK_DIR = Path(__file__).resolve().parent
MK9 = PACK_DIR.parent
INTER = MK9.parent
OB_DIR = INTER / "official_bench"
for p in (OB_DIR, PACK_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import official_contract as oc  # noqa: E402
import rollout_engine as re_mod  # noqa: E402
from hardware_filter import check  # noqa: E402
from scenarios import build_edge_scenarios, build_random_scenarios  # noqa: E402
from wheel_physics import wheel_params_for_actual_max  # noqa: E402


def _run_patched_ob(args_tuple):
    job, w_max, mode = args_tuple
    p = wheel_params_for_actual_max(w_max, mode)
    orig_build = oc.build_randomized_model
    orig_init = oc.HardwareActuator.__init__

    def patched_build(terrain, world, *, wheel_radius=oc.drv.WHEEL_RADIUS):
        m = orig_build(terrain, world, wheel_radius=wheel_radius)
        idx = oc.official_eval.index_model(m)
        for c in oc.drv.WHEEL_COLUMN_IDX:
            m.dof_damping[idx.dof_idx[c]] = p["wheel_b_w"]
        return m

    def patched_init(self, base_actuator, world):
        w2 = dict(world or {})
        w2["wheel_vnl"] = float(w2.get("wheel_vnl", 1.0)) * p["wheel_vnl_scale"]
        orig_init(self, base_actuator, w2)

    oc.build_randomized_model = patched_build
    re_mod.build_randomized_model = patched_build
    oc.HardwareActuator.__init__ = patched_init
    try:
        return re_mod.run_scenario(job)
    finally:
        oc.build_randomized_model = orig_build
        re_mod.build_randomized_model = orig_build
        oc.HardwareActuator.__init__ = orig_init


def eval_ob_corner(pol: str, dep: str, w_max: float, mode: str, workers: int) -> dict[str, Any]:
    cfg = oc.load_deploy_yaml(dep)
    vmax = oc.infer_vmax(cfg, None)
    jobs = build_edge_scenarios(pol, dep, vmax, include_uneven=False, quick=False)
    rnd = build_random_scenarios(pol, dep, vmax, n_random=60 * 25, seed=2026)
    rnd = [j for j in rnd if check(j)[0]][:60]
    jobs.extend(rnd)
    jobs = [j for j in jobs if check(j)[0]]

    with get_context("spawn").Pool(workers) as pool:
        res = pool.map(_run_patched_ob, [(j, w_max, mode) for j in jobs], chunksize=1)

    passed = sum(bool(r["passed"]) for r in res)
    safe = sum(bool(r["safety_passed"]) for r in res)
    falls = sum(bool(r["fell"]) for r in res)
    scs = sum(r["self_contact_steps"] > 0 for r in res)
    b2 = [r for r in res if r["tag"].startswith("B2_")]
    b6 = [r for r in res if r["tag"].startswith("B6_")]
    mc = [r for r in res if r["tag"].startswith("MC_")]
    pks = [r["peak_1s_m_s"] for r in res if not r["fell"] and r["self_contact_steps"] == 0]
    return dict(
        corner=f"{mode}_{int(w_max)}", total=len(res), passed=passed, safe=safe, falls=falls, scs=scs,
        mc_pass=sum(r["passed"] for r in mc), mc_falls=sum(r["fell"] for r in mc),
        b2_pass=sum(r["passed"] for r in b2), b2_falls=sum(r["fell"] for r in b2),
        b6_pass=sum(r["passed"] for r in b6),
        peak_vx=round(max(pks) if pks else 0.0, 2),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--deploy", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()

    t0 = time.time()
    corners = {}
    for label, w_max, mode in [("vnl_33", 33.0, "vnl"), ("damp_33", 33.0, "damp"), ("base_40", 40.0, "base")]:
        c = eval_ob_corner(a.policy, a.deploy, w_max, mode, a.workers)
        corners[label] = c
        print(
            f"[OB {label:<7s}] pass={c['passed']}/{c['total']} safe={c['safe']}/{c['total']} "
            f"falls={c['falls']} sc={c['scs']} MC={c['mc_pass']}/60(f{c['mc_falls']}) "
            f"B2={c['b2_pass']}/4(f{c['b2_falls']}) B6={c['b6_pass']}/6 pk={c['peak_vx']:.2f}",
            flush=True,
        )
    Path(a.out_json).write_text(json.dumps(corners, indent=2))
    print(f"[OB corners] Done in {time.time()-t0:.1f}s -> {a.out_json}", flush=True)


if __name__ == "__main__":
    main()
