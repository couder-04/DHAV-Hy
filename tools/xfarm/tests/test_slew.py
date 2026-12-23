"""Training-time wheel limiter: the same rule as the export governor."""

import pytest

torch = pytest.importorskip("torch")

from xfarm.slew import limit, settings  # noqa: E402


def _act(w):
    a = torch.zeros(1, 16)
    a[:, 3::4] = w
    return a


def test_off_by_default():
    assert settings({}) is None
    assert settings({"train_governor": False}) is None
    assert settings({"train_governor": True})["a_max"] == 1.6


def test_straight_slews_and_caps():
    prev = _act(7.5)
    out = limit(_act(100.0), prev, torch.tensor([[3.0, 0.0, 0.0]]), 7.7, 0.1)
    assert out[0, 3::4].tolist() == pytest.approx([7.6] * 4)
    assert limit(_act(100.0), _act(7.68), torch.tensor([[3.0, 0.0, 0.0]]), 7.7, 0.1)[0, 3] == pytest.approx(7.7)


def test_turning_and_legs_untouched():
    a = _act(100.0)
    a[:, 0] = 2.0
    assert limit(a, _act(0.0), torch.tensor([[3.0, 0.0, 0.5]]), 7.7, 0.1).equal(a)
    assert limit(a, _act(0.0), torch.tensor([[3.0, 0.0, 0.0]]), 7.7, 0.1)[0, 0] == 2.0
