"""Does the official backend on the rig reproduce the organisers' package?

Runs one scenario twice with every delay and every noise source set to zero:

  package   official_bench_package/rollout_engine.run_scenario, policy in this process
  rig       official_hil.run_job, policy on a brain (onboard.py) reached over UDP, MODEL delays all 0

With no delay and no noise the two are the same closed loop, so their summaries must agree up to float32 wire
rounding. A difference here is a difference in physics, plant, observation or grading between the rig and the
package, not a property of the policy. Exit code 0 when every compared field is within tolerance.

  python scripts/official_parity.py --policy final.pt [--pi 127.0.0.1 --sensor-port 47010 --target-port 47011]
                                    [--world '{"slope_deg": 10}'] [--vx 1.0] [--secs 8]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

HIL = Path(__file__).resolve().parents[1]
if str(HIL) not in sys.path:
    sys.path.insert(0, str(HIL))

import official_hil as OH  # noqa: E402
import wire  # noqa: E402

# field -> absolute tolerance. Loose enough for float32 sensor packets, far below any modelling difference.
TOL = {"x_end_m": 0.15, "peak_1s_m_s": 0.08, "speed_mean_m_s": 0.05, "vx_ratio": 0.03, "yaw_ratio": 0.05,
       "knee_min_m": 0.01, "hip_abs_max": 0.02, "roll_maxabs_deg": 1.0, "pitch_maxabs_deg": 1.0,
       "lane_max_m": 0.10, "standstill_creep_m": 0.02, "contact_all_frac": 0.08, "cot": 0.05}
EXACT = ("fell", "self_contact_steps")


def compare(pkg: dict, rig: dict) -> list[tuple[str, object, object, bool]]:
    rows = [(k, pkg.get(k), rig.get(k), pkg.get(k) == rig.get(k)) for k in EXACT]
    rows += [(k, pkg.get(k), rig.get(k), abs(float(pkg[k]) - float(rig[k])) <= tol) for k, tol in TOL.items()]
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--policy", required=True)
    ap.add_argument("--deploy", default=None)
    ap.add_argument("--pi", default="127.0.0.1")
    ap.add_argument("--sensor-port", type=int, default=wire.SENSOR_PORT)
    ap.add_argument("--target-port", type=int, default=wire.TARGET_PORT)
    ap.add_argument("--world", default="{}", help="extra world keys as JSON, e.g. '{\"slope_deg\": 10}'")
    ap.add_argument("--vx", type=float, default=1.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--secs", type=float, default=8.0)
    a = ap.parse_args(argv)

    deploy = a.deploy or str(Path(a.policy).parent / "deploy.yaml")
    world = {"obs_noise_mult": 0.0, "seed": 7, **json.loads(a.world)}
    raw = {"tag": "parity", "policy": str(a.policy), "deploy": deploy, "terrain": "flat", "duration_s": a.secs,
           "cmd_sched": [[0.0, 0.0, 0.0, 0.0], [1.0, a.vx, 0.0, a.wz], [a.secs - 2.5, 0.0, 0.0, 0.0]],
           "world": world, "checks": {}, "pushes": []}
    _OC, RE = OH._ensure_pkg()
    pkg = RE.run_scenario(dict(raw))

    with tempfile.TemporaryDirectory() as td:
        job = {"case": {"id": "parity", "backend": "official", "spec": raw}, "policy": str(a.policy),
               "deploy": deploy, "seed": 0,
               "link": {"pi": a.pi, "sensor_port": a.sensor_port, "target_port": a.target_port, "clock": "sim",
                        "delay_from": "fixed", "fixed_delay_ms": 0.0, "bus_delay_ms": 0.0}}
        jp = Path(td) / "parity.json"
        jp.write_text(json.dumps(job))
        tp = OH.run_job(jp, {"out": str(Path(td) / "out")})
        timing = json.loads(tp.read_text())
    rig = timing["result"]["summary"]
    lat = timing["latency"]
    rows = compare(pkg, rig)
    print(f"\nofficial parity, world {world}, cmd vx {a.vx:g} wz {a.wz:g}, {a.secs:g} s")
    print(f"rig applied delay: mean {lat.get('applied_mean_ms')} ms (MODEL parts are all 0; what is left is the "
          f"brain's own compute rounded to a physics step)")
    print(f"{'field':22s} {'package':>12s} {'rig':>12s}")
    for k, p, r, ok in rows:
        print(f"{k:22s} {p!s:>12s} {r!s:>12s}  {'ok' if ok else 'DIFFERS'}")
    bad = [k for k, _, _, ok in rows if not ok]
    print("PARITY OK" if not bad else f"PARITY BROKEN: {', '.join(bad)}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
