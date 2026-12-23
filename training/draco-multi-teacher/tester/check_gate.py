#!/usr/bin/env python3
"""Official Gate Verification Inspector for Benchmark Suite v1.2.1 Results.

Follows the exact selection contract in envsuite/selection.py:
1. Gate points:
   - dash_standing
   - stress scenarios where meta['inside_training_range'] == True
2. Gate failure criteria at any gate point:
   - survival < 1 (fall)
   - self_collision_s > 0.0 or trunk_contact == True
   - peak_tilt_deg >= 70 deg
   - sat80_gate_ok == False (torque > 80% available for > 0.10s)
"""

import json
import sys
from pathlib import Path

def check_gate(results_path: str) -> bool:
    path = Path(results_path)
    if not path.is_file():
        print(f"[ERROR] Results file not found: {path}")
        return False

    with open(path) as f:
        data = json.load(f)

    scenarios = data.get("scenarios", {})
    fails: list[str] = []
    gate_points_count = 0

    print("\n" + "=" * 75)
    print(f" OFFICIAL BENCHMARK GATE VERIFICATION : {path.name}")
    print("=" * 75)

    for env_name, sc_data in scenarios.items():
        is_dash = "dash" in env_name
        is_stress = env_name.startswith("stress_")

        for pt in sc_data.get("points", []):
            for tr in pt:
                meta = tr.get("meta") or {}
                inside_range = meta.get("inside_training_range", True)
                is_gate_pt = is_dash or (is_stress and inside_range)

                if not is_gate_pt:
                    continue

                gate_points_count += 1
                tn = tr.get("trial", "point")
                tag = f"{env_name}/{tn}"

                surv = tr.get("survival", 1)
                col_s = tr.get("self_collision_s", 0.0)
                trunk = tr.get("trunk_contact", False)
                tilt = tr.get("peak_tilt_deg", 0.0)
                sat80_ok = tr.get("sat80_gate_ok", True)
                sat80_run = tr.get("sat80_max_run_s", 0.0)

                reasons = []
                if surv < 1:
                    reasons.append("survival < 1")
                if col_s > 0.0 or trunk:
                    reasons.append(f"self-collision ({col_s:.2f}s)")
                if tilt >= 70.0:
                    reasons.append(f"tilt >= 70 ({tilt:.1f}deg)")
                if not sat80_ok or sat80_run > 0.10:
                    reasons.append(f"sat80 > 0.10s ({sat80_run:.2f}s)")

                if reasons:
                    fail_str = f"FAILED: {', '.join(reasons)}"
                    fails.append(f"{tag}: {fail_str}")
                    print(f"  [X] {tag:35s} -> {fail_str}")
                else:
                    print(f"  [OK] {tag:35s} -> sat80={sat80_run:5.2f}s | col={col_s:5.2f}s | PASS")

    print("\n" + "=" * 75)
    print(f" Evaluated {gate_points_count} Gate Points across Scenarios.")
    if not fails:
        print(" FINAL OFFICIAL GATE VERDICT: 100% PASS (0 GATE VIOLATIONS)")
    else:
        print(f" FINAL OFFICIAL GATE VERDICT: FAIL ({len(fails)} VIOLATIONS)")
        for f_msg in fails:
            print(f"   * {f_msg}")
    print("=" * 75 + "\n")
    return len(fails) == 0

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 check_gate.py <results.json>")
        sys.exit(1)
    passed = check_gate(sys.argv[1])
    sys.exit(0 if passed else 1)
