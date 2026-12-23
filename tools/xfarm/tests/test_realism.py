"""xfarm 3.0 realism: the section-7 items it handles, and the off switch (the event terms
need mjlab; checked on the real starter task: all 11 items + payload applied, the motor
envelope draws differ per robot after a reset, wheel condim 6)."""

import sys

from xfarm import randomisation as R
from xfarm import realism as X


def test_handles_every_unsupported_item():
    unsupported = {k for k, (_r, kind, _n) in R.SECTION7.items() if kind == "unsupported"}
    assert unsupported == set(X.HANDLED)


def test_off_switch_and_no_mjlab(monkeypatch):
    # Block mjlab so this behaves the same whether or not it is installed.
    for name in [m for m in sys.modules if m.startswith("mjlab.")] + ["mjlab"]:
        monkeypatch.setitem(sys.modules, name, None)

    class Cfg:
        events: dict = {}
    assert X.apply_realism(Cfg(), {"realism": False}, R.resolved({})) == ([], {"realism": "disabled"})
    w, rep = X.apply_realism(Cfg(), {}, R.resolved({}))
    assert rep == {} and "mjlab unavailable" in w[0]
