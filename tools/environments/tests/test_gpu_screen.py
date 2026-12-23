import pytest

from envsuite.gpu_screen import split_bots, verdict


def test_bots_split_equally_by_default_and_add_up():
    got = split_bots(10, ["a", "b", "c"])
    assert sum(got.values()) == 10 and max(got.values()) - min(got.values()) <= 1


def test_shares_and_counts_both_work():
    assert split_bots(100, ["a", "b"], {"a": 0.75, "b": 0.25}) == {"a": 75, "b": 25}
    assert split_bots(100, ["a", "b"], {"a": 30, "b": 10}) == {"a": 75, "b": 25}


def test_an_environment_left_out_gets_no_bots():
    assert split_bots(10, ["a", "b"], {"a": 1.0}) == {"a": 10}


def test_a_bad_split_is_refused():
    with pytest.raises(ValueError, match="unknown"):
        split_bots(10, ["a"], {"z": 1.0})
    with pytest.raises(ValueError, match="no bots"):
        split_bots(10, ["a"], {"a": 0})


def test_the_screen_coarsens_height_grids_but_keeps_the_ground():
    from envsuite import farms as F
    from envsuite.gpu_screen import coarsen
    terrain = F.load_farm("farm_speed").envs["course_bumps_10cm"].terrain
    coarse = coarsen(terrain)
    fine, rough = terrain.hfields[0], coarse.hfields[0]
    assert rough.heights.shape[0] < fine.heights.shape[0] / 3 and rough.heights.shape[1] < fine.heights.shape[1] / 3
    assert abs((rough.x1 - rough.x0) / (rough.heights.shape[1] - 1) - 0.2) < 1e-6
    assert abs(rough.x1 - fine.x1) < 0.3 and rough.heights.max() > 0.08
    assert terrain.hfields[0].heights.shape == fine.heights.shape       # the reference terrain is untouched


def test_flat_ground_is_left_alone():
    from envsuite import farms as F
    from envsuite.gpu_screen import coarsen
    terrain = F.load_farm("farm_speed").envs["course_flat"].terrain
    assert coarsen(terrain) is terrain


def test_verdict_needs_every_environment_to_pass():
    assert verdict({"a": {"survival": 0.9}, "b": {"survival": 0.8}})["pass"]
    v = verdict({"a": {"survival": 0.9}, "b": {"survival": 0.5}})
    assert not v["pass"] and v["weak"] == ["b"]
    assert not verdict({})["pass"]
