"""Task 6b: official package helpers (strip timing, B1 collapse, hardware filter)."""
from __future__ import annotations

import sys
from pathlib import Path

HIL = Path(__file__).resolve().parents[1]
OPS = HIL.parent
XT = OPS.parent
for p in (HIL, OPS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from official_hil import TIMING_KEYS, drop_b1_keep_pi_nominal, strip_timing  # noqa: E402


def test_strip_timing_leaves_motor_and_ground_keys():
    w = {
        "cmd_delay_ms": 40.0,
        "obs_delay_ms": 10.0,
        "leg_kt": 0.85,
        "mu": 0.5,
        "payload_kg": 7.0,
        "seed": 1,
    }
    out, notes = strip_timing(w)
    assert all(k not in out for k in TIMING_KEYS)
    assert out["leg_kt"] == 0.85 and out["mu"] == 0.5 and out["payload_kg"] == 7.0
    assert notes["cmd_delay_ms"] == 40.0 and notes["obs_delay_ms"] == 10.0


def test_hardware_filter_partition_matches_package():
    # Assert non-B1 realistic count separately from B1 quirks (#20) — do NOT assert kept==26 on raw 42
    from official_bench_package.scenarios import build_edge_scenarios
    from official_bench_package.hardware_filter import check

    edges = build_edge_scenarios("/p.pt", "/d.yaml", 8.0, include_uneven=True)
    assert len(edges) == 42
    non_b1 = [j for j in edges if not str(j.get("tag", "")).startswith("B1_")]
    realistic_non_b1 = [j for j in non_b1 if check(j)[0]]
    assert len(realistic_non_b1) == 24
    # After drop_b1_keep_pi_nominal: 24 + pi_nominal = 25 realistic (#lock ob-realistic)


def test_b1_collapsed_to_pi_nominal():
    from official_bench_package.scenarios import build_edge_scenarios

    edges = build_edge_scenarios("/p.pt", "/d.yaml", 8.0, include_uneven=True)
    quick = build_edge_scenarios("/p.pt", "/d.yaml", 8.0, include_uneven=True, quick=True)
    assert len(edges) == 42 and len(quick) == 28  # 27 without uneven — never use 27 when uneven is on
    rig = drop_b1_keep_pi_nominal(edges)
    qrig = drop_b1_keep_pi_nominal(quick)
    assert len(rig) == 34 and len(qrig) == 26
    assert {j["tag"] for j in rig if j["tag"].startswith("B1_")} == set()
    assert sum(1 for j in rig if j["tag"] == "pi_nominal") == 1
