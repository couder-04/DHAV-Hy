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
    # the catalog keeps stress cases (tagged) and drops ideal worlds and duplicates:
    # om 78 - 3 duplicates, rob 36 - 2 duplicates, g6 32 - 4 ideal L rows + 12 S rows on `combined`;
    # std 23 + the 24-case stick sweep and 2 diag holds sim2real_bench now has, so env keeps only its 10 rand worlds
    assert {k: n[k] for k in ("std", "gate", "env", "bat", "om", "rob", "g6", "terra")} == {
        "std": 49, "gate": 23, "env": 10, "bat": 27, "om": 75, "rob": 34, "g6": 40, "terra": 5,
    }
    assert len(S["everything"]) == 222 and len(S["full"]) == 21
    assert len(S["ladder"]) == 214
    assert [len(S[k]) for k in (
        "stage1_smoke", "stage2_core", "stage3_command", "stage4_plant",
        "stage5_tracks", "stage6_gate6", "stage7_organiser")] == [7, 14, 39, 50, 14, 16, 74]


def test_no_suite_but_stress_holds_a_case_the_robot_cannot_meet():
    stress = {cid for cid, c in C.items() if c.stress}
    assert len(stress) == 65
    for name, ids in S.items():
        if name in ("stress", "ob-stress") or name.startswith("_"):
            continue
        assert not (set(ids) & stress), f"{name} holds stress cases: {sorted(set(ids) & stress)[:3]}"
    assert set(S["stress"]) | set(S["ob-stress"]) == stress
    assert set(CAT.stress_cases()) == stress


def test_removed_cases_are_ideal_worlds_or_duplicates():
    removed = CAT.removed_cases()
    assert len(removed) == 48 and not (set(removed) & set(C))
    assert sum(k.startswith("env/") for k in removed) == 26
    assert all(("duplicate of" in why) or ("mathematical robot" in why) for why in removed.values())
    # the four gate-6 rows on the neutral profile are the ideal world: no delay spread, no noise, no error
    assert {k for k in removed if k.startswith("g6/L_ideal")} == {
        f"g6/L_ideal_flat_cmd{v}" for v in (4, 6, 9, 11)}
    for cid, why in removed.items():
        if "duplicate of" in why:
            assert why.split("duplicate of ", 1)[1].split(" ", 1)[0] in C


def test_stairs_tracks_are_unscored_whatever_the_case_is_called():
    assert C["bat/obst_1.5"].unscored and C["std/temple_1"].unscored and C["om/rw_stairs8_vx1"].unscored
    assert not C["std/hold_5"].unscored and not C["std/hold_5"].stress


def test_envsuite_is_one_case_per_trial():
    es = [c for c in C.values() if c.catalog == "es"]
    assert len(es) == 172 and all(c.backend == "envsuite" and c.spec["scenario"] for c in es)
    assert "es/terrain_sweep_flat:flat_vx_1_00" in C or any(k.startswith("es/terrain_sweep_flat:") for k in C)
    # 157: es/stress_obs_delay:obs_delay_p20_00 is 20 ms command to motor + 20 ms sensor age, past the 30 ms cap
    assert len(S["es"]) == 157 and len(S["es-quick"]) == 15
    assert C["es/stress_payload_mass:payload_mass_p20_00"].stress if \
        "es/stress_payload_mass:payload_mass_p20_00" in C else any(
            c.stress for k, c in C.items() if k.startswith("es/stress_payload_mass:"))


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
    # `hard` is past the robot's limits: kept loadable, never in stage 6. Stage 6 runs the same grounds,
    # speeds and seeds on `combined`, the widest profile inside the limits.
    assert "profile hard" in c.stress and c.id not in S["stage6_gate6"] and c.id in S["stress"]
    twin = C["g6/S_combined_ramp25_up_cmd6_s202"]
    assert twin.pin == {"profile": "combined", "seed": 202} and not twin.stress
    assert twin.spec["cmd"] == c.spec["cmd"] and twin.id in S["stage6_gate6"]
    assert all(C[k].pin["profile"] in ("realistic", "combined") for k in S["stage6_gate6"])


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
    ob = {k for k, c in C.items() if c.catalog == "ob"}
    assert len(ob) == 34
    assert all(C[k].backend == "official" and C[k].scorer == "official" for k in ob)
    tags = {C[k].spec["tag"] for k in ob}
    assert "pi_nominal" in tags and not any(t.startswith("B1_") for t in tags)
    # the package's own hardware filter splits its edge list: 25 the robot can meet, 9 it cannot
    assert set(S["ob-realistic"]) | set(S["ob-stress"]) == ob
    assert not (set(S["ob-realistic"]) & set(S["ob-stress"]))
    assert len(S["ob-realistic"]) == 25 and len(S["ob-stress"]) == 9
    assert set(S["ob-edges"]) == set(S["ob-realistic"]) == set(S["ob-all"])
    assert len(S["ob-quick"]) == 20 and set(S["ob-quick"]) <= set(S["ob-realistic"])


def test_every_case_has_a_known_scorer_and_backend():
    assert {c.scorer for c in C.values()} <= {"bench_std", "gate_s2r", "battery", "om", "envsuite", "official"}
    assert {c.backend for c in C.values()} <= {"drive", "envsuite", "official"}
