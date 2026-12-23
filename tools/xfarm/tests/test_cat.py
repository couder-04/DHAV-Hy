"""xfarm 3.0 CaT: settings and the termination-probability formula (the probe and CatPPO
need mjlab / rsl_rl; checked on the real starter task: CatPPO built, fractional dones stored)."""

import pytest

from xfarm import cat


def test_settings():
    assert cat.settings({})["enabled"] is False
    s = cat.settings({"cat": True})
    assert s["enabled"] and s["torque_u0"] == 0.75 < 0.80 and len(s["p_end"]) == len(cat.NAMES) == 6
    assert cat.settings({"cat": {"enabled": True, "torque_u0": 0.7}})["torque_u0"] == 0.7


def test_delta_formula():
    torch = pytest.importorskip("torch")
    c = torch.tensor([[0.5, 0, 0, 0, 0, 0], [0, 0, 2.0, 0, 0, 0], [0, 0, 0, 0, 0, 0.0]])
    d = cat.cat_delta(c, torch.ones(6), torch.tensor([0.4, 0.4, 0.9, 0.5, 0.4, 0.4]))
    assert d.tolist() == pytest.approx([0.2, 0.9, 0.0])   # clipped at 1 x p, max over constraints
