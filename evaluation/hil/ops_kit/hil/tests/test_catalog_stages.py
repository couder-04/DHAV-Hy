"""Part A seven-stage ladder membership."""
from __future__ import annotations

import catalog as CAT


def test_stage_counts_and_disjoint():
    m = CAT.stage_membership()
    CAT.assert_ladder_invariants(m)
    assert {k: len(v) for k, v in m.items()} == {
        "stage1_smoke": 8,
        "stage2_core": 15,
        "stage3_command": 39,
        "stage4_plant": 63,
        "stage5_tracks": 15,
        "stage6_gate6": 32,
        "stage7_organiser": 78,
    }


def test_suites_ladder_and_batch_map():
    S = CAT.suites()
    assert len(S["ladder"]) == 250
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
    for name in CAT.GATE_DUPES_DROPPED:
        assert f"gate/{name}" not in ladder
        assert f"std/{name}" in ladder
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


def test_std_split_covers_23():
    assert len(CAT.STAGE1_SMOKE) + len(CAT.STAGE2_CORE) == 23
    assert set(CAT.STAGE1_SMOKE).isdisjoint(CAT.STAGE2_CORE)
