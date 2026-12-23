"""Part A seven-stage ladder membership."""
from __future__ import annotations

import catalog as CAT


def test_stage_counts_and_disjoint():
    m = CAT.stage_membership()
    CAT.assert_ladder_invariants(m)
    assert {k: len(v) for k, v in m.items()} == {
        "stage1_smoke": 7,
        "stage2_core": 14,
        "stage3_command": 39,
        "stage4_plant": 50,
        "stage5_tracks": 14,
        "stage6_gate6": 16,
        "stage7_organiser": 74,
    }
    assert sum(len(v) for v in m.values()) == CAT.LADDER_TOTAL == 214


def test_no_stage_holds_a_stress_or_removed_case():
    m = CAT.stage_membership()
    removed, stress = CAT.out_of_catalog()
    for stage, ids in m.items():
        assert not (set(ids) & set(stress)), stage
        assert not (set(ids) & set(removed)), stage


def test_a_stage_keeps_the_surviving_copy_of_a_duplicate():
    """sim2real_bench's bench_std learned the stick sweep and the two diag holds, so env/ev_* are now duplicates of
    std/ev_*: stage 3 must run the std copies instead of losing the 26 cases."""
    removed = CAT.removed_cases()
    m = CAT.stage_membership()
    assert all(CAT._kept_twin(c, removed) not in removed for c in removed if removed[c].startswith("duplicate of"))
    ev, diag = CAT._env_ev_and_diag()
    stage3 = set(m["stage3_command"])
    assert len(ev) == 24 and len(diag) == 2
    assert all(CAT._kept_twin(c, removed) in stage3 for c in ev + diag)
    S = CAT.suites()
    assert len(S["evsweep"]) == 24 and len(S["diag"]) == 2


def test_suites_ladder_and_batch_map():
    S = CAT.suites()
    assert len(S["ladder"]) == 214
    assert S["stage1_smoke"] == list(CAT.STAGE1_SMOKE)
    assert CAT.batch_for_stage("stage4_plant") == 4
    assert CAT.batch_for_stage("stage5_tracks") == 4
    assert CAT.batch_for_stage("stage6_gate6") == 5
    assert CAT.batch_for_stage("stage7_organiser") == 5


def test_track_flags():
    assert CAT.track_flags("stage1_smoke") == (False, False)
    assert CAT.track_flags("stage5_tracks") == (True, True)
    assert CAT.track_flags("stage6_gate6") == (True, True)
    assert CAT.track_flags("stage7_organiser") == (False, False)


def test_gate_dupes_dropped_std_kept():
    m = CAT.stage_membership()
    ladder = set()
    for ids in m.values():
        ladder.update(ids)
    stress = CAT.stress_cases()
    for name in CAT.GATE_DUPES_DROPPED:
        assert f"gate/{name}" not in ladder
        # the std twin stays in the ladder unless the track itself is one the robot cannot meet (ice: slip_*)
        assert (f"std/{name}" in ladder) != (f"std/{name}" in stress)
    assert len(CAT.GATE_ONLY) == 13
    for name in CAT.GATE_ONLY:
        assert f"gate/{name}" in m["stage3_command"]


def test_official_min_1_independent():
    ob = CAT.official_min_1()
    assert ob["batch"] is None
    assert ob["randomize"] is None
    assert ob["overlays"] is None
    assert ob["case_id"] == "ob/pi_nominal"
    assert ob["case_id"] not in CAT.suites()["stage7_organiser"]


def test_std_split_covers_the_realistic_std_cases():
    # 23 std cases, minus the two on the ice track (slip_6, slip_full): stress, not part of any stage
    assert len(CAT.STAGE1_SMOKE) + len(CAT.STAGE2_CORE) == 21
    assert set(CAT.STAGE1_SMOKE).isdisjoint(CAT.STAGE2_CORE)
    assert {"std/slip_6", "std/slip_full"} <= set(CAT.stress_cases())
