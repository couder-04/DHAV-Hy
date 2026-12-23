"""xfarm 3.0 gate terms: settings resolution (the terms themselves need mjlab; checked on a
real starter task: all five added, each fires under the matching condition)."""

import sys

from xfarm import gate_terms as G
from xfarm.rewards_map import TASK_NAMES


def test_defaults_and_overrides():
    s = G.settings({})
    assert set(s) == {"self_collision", "joint_limits", "mech_power", "torque_headroom", "heading_hold"}
    assert s["torque_headroom"]["u0"] == 0.75 < 0.80       # below the suite gate's 80 %
    s = G.settings({"gate_terms": {"torque_headroom": {"u0": 0.7}, "heading_hold": False, "mech_power": -1e-4}})
    assert s["torque_headroom"] == {"weight": -1.0, "u0": 0.7} and "heading_hold" not in s
    assert s["mech_power"]["weight"] == -1e-4
    assert G.settings({"gate_terms": False}) is None


def test_section6_terms_now_map_to_real_terms():
    for name in ("self_collision", "joint_limits", "mech_power"):
        assert TASK_NAMES[name] == name


def test_without_mjlab_it_only_warns(monkeypatch):
    # Block mjlab so this behaves the same whether or not it is installed.
    for name in [m for m in sys.modules if m.startswith("mjlab.")] + ["mjlab"]:
        monkeypatch.setitem(sys.modules, name, None)

    class Cfg:
        rewards: dict = {}
    w = G.apply_gate_terms(Cfg(), {})
    assert Cfg.rewards == {} and "mjlab unavailable" in w[0]
