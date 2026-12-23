"""xfarm 3.0: terrain set and warm start switches (the real task was checked: 11 terrains build and
step; during critic_iters updates the actor does not move and the critic does)."""

from xfarm import cat
from xfarm.terrain_set import apply_terrain_set


class Cfg:
    class scene:
        terrain = None


def test_terrain_set_is_opt_in():
    assert apply_terrain_set(Cfg(), {}) == []
    assert "unknown" in apply_terrain_set(Cfg(), {"terrain_set": "v9"})[0]
    assert "no terrain generator" in apply_terrain_set(Cfg(), {"terrain_set": "v3"})[0]


def test_no_warm_start_changes_nothing():
    class Agent:
        class algorithm:
            class_name = "PPO"
            learning_rate = 1e-3
    assert cat.apply_warm_start(Agent, {}) == []
    assert Agent.algorithm.class_name == "PPO" and Agent.algorithm.learning_rate == 1e-3
    assert cat.DEFAULTS["critic_iters"] == 0
