"""Full Case.load catalog (Task 6)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

HIL = Path(__file__).resolve().parents[1]
XT = HIL.parents[1]
for p in (HIL, XT / "sim2real_bench", XT / "ops_kit" / "bench"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import catalog as CAT  # noqa: E402

C = CAT.load(11.0, 4.0)
S = CAT.suites(C)


def test_counts_per_catalog():
    n = {}
    for c in C.values():
        n[c.catalog] = n.get(c.catalog, 0) + 1
    assert {k: n[k] for k in ("std", "gate", "env", "bat", "om", "rob", "g6", "terra")} == {
        "std": 23, "gate": 23, "env": 36, "bat": 27, "om": 78, "rob": 36, "g6": 32, "terra": 5,
    }
    assert len(S["everything"]) == 260 and len(S["full"]) == 23
    assert len(S["ladder"]) == 250
    assert [len(S[k]) for k in (
        "stage1_smoke", "stage2_core", "stage3_command", "stage4_plant",
        "stage5_tracks", "stage6_gate6", "stage7_organiser")] == [8, 15, 39, 63, 15, 32, 78]


def test_std_cases_are_unchanged_from_bench_std():
    import s2r_hil as H
    cases, _ = H.hil_cases(11.0, 4.0)
    c = C["std/hold_5"]
    assert c.spec["track"] == cases["hold_5"]["track"] and c.exact


def test_om_translation():
    c = C["om/rw_ramp10_down_vx3"]
    assert c.spec["ramp_deg"] == 10.0 and math.isclose(abs(c.spec["slope_heading"]), math.pi) and not c.exact
    d = next(v for k, v in C.items() if k.startswith("om/ps_mu"))
    assert d.spec["surface"].startswith("mu:")
    e = next(v for k, v in C.items() if k.startswith("om/") and v.spec.get("payload"))
    assert len(e.spec["payload"]) == 4 and e.spec["payload"][3] > 1.0  # cm, not m


def test_env_evsweep_needs_noclip_and_rand_uses_random_tracks():
    assert all(C[k].spec.get("noclip") for k in S["evsweep"])
    assert all(15 <= C[k].spec["track"] <= 24 for k in S["rand"])


def test_g6_pins_and_ramped_command():
    c = C["g6/S_hard_ramp25_up_cmd6_s202"]
    assert c.pin == {"profile": "hard", "seed": 202} and c.spec["track"] == 14
    assert c.spec["cmd"].split(";")[0] == "0.00:0.000,0" and c.spec["cmd"].split(";")[-1] == "1.50:6.000,0"


def test_g6_profiles_with_act_delay_are_inexact_and_map_model_delay():
    import numpy as np
    import pytest
    import s2r

    def _act_key(r):
        return "act_delay" if "act_delay" in r else ("act_delay_ms" if "act_delay_ms" in r else None)

    delayed = set()
    for name, r in s2r.RANGES.items():
        k = _act_key(r)
        if k is None:
            continue
        lo_hi = r[k]
        mx = float(lo_hi[1] if isinstance(lo_hi, (list, tuple)) else lo_hi)
        if mx > 0:
            delayed.add(name)
    assert delayed >= {"realistic", "standard", "organiser", "combined", "hard", "delay_x"}
    assert "neutral" not in delayed
    hard_g6s = [c for c in C.values() if c.catalog == "g6" and c.pin and c.pin.get("profile") == "hard"]
    assert hard_g6s and all(c.exact is False for c in hard_g6s)
    for c in C.values():
        if c.catalog != "g6" or not c.pin or c.pin.get("profile") not in delayed:
            continue
        r = s2r.RANGES[c.pin["profile"]]
        key = _act_key(r)
        assert c.exact is False
        assert c.spec.get("model_fixed_delay_ms") == pytest.approx(float(np.mean(r[key])), abs=0.01)


def test_official_edges_and_filters():
    assert len(S["ob-edges"]) == 34 and len(S["ob-quick"]) == 26
    assert all(C[k].backend == "official" and C[k].scorer == "official" for k in S["ob-edges"])
    tags = {C[k].spec["tag"] for k in S["ob-edges"]}
    assert "pi_nominal" in tags and not any(t.startswith("B1_") for t in tags)
    assert set(S["ob-realistic"]) | set(S["ob-stress"]) == set(S["ob-edges"])
    assert not (set(S["ob-realistic"]) & set(S["ob-stress"]))
    assert len(S["ob-realistic"]) == 25 and len(S["ob-stress"]) == 9


def test_every_case_has_a_known_scorer_and_backend():
    assert {c.scorer for c in C.values()} <= {"bench_std", "gate_s2r", "battery", "om", "envsuite", "official"}
    assert {c.backend for c in C.values()} <= {"drive", "envsuite", "official"}
