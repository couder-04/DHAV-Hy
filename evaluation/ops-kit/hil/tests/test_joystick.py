import sys
import types
from pathlib import Path

import pytest

RPI4 = Path(__file__).resolve().parents[2] / "rpi4"
if str(RPI4) not in sys.path:
    sys.path.insert(0, str(RPI4))
import pi_live  # noqa: E402


def _args(deadzone=0.06, vx_throttle=False):
    return types.SimpleNamespace(vx_axis=1, vx_sign=-1.0, vy_axis=0, vy_sign=-1.0,
                                 wz_axis=3, wz_sign=-1.0, vx_throttle=vx_throttle, deadzone=deadzone)


def test_split_gains_and_smooth_deadzone_both_directions(monkeypatch):
    monkeypatch.setitem(pi_live.DRIVE, "lim", {"vx": (-1.5, 11.0), "vy": (-0.5, 0.5), "wz": (-1.0, 1.0)})
    a = _args(deadzone=0.06)

    # Inside and on the edge of the dead zone: exact zero
    assert pi_live.map_axes(a, {1: 0.0}) == [0.0, 0.0, 0.0]
    assert pi_live.map_axes(a, {1: -0.059, 0: 0.06, 3: -0.04}) == [0.0, 0.0, 0.0]

    # Just outside the dead zone: rises smoothly from 0 (no 0.66 m/s step jump)
    just_fwd = pi_live.map_axes(a, {1: -0.07})[0]
    just_rev = pi_live.map_axes(a, {1: 0.07})[0]
    assert 0.0 < just_fwd < 0.2
    assert -0.05 < just_rev < 0.0

    # Half travel past dead zone in each direction hits half of THAT direction's limit
    mid = 0.06 + 0.5 * (1.0 - 0.06)
    assert pi_live.map_axes(a, {1: -mid})[0] == pytest.approx(5.5, abs=2e-3)
    assert pi_live.map_axes(a, {1: mid})[0] == pytest.approx(-0.75, abs=2e-3)

    # Full stick in each direction hits exact policy limits (+11.0 forward, -1.5 reverse)
    assert pi_live.map_axes(a, {1: -1.0, 0: -1.0, 3: 1.0}) == [11.0, 0.5, -1.0]
    assert pi_live.map_axes(a, {1: 1.0, 0: 1.0, 3: -1.0}) == [-1.5, -0.5, 1.0]


def test_rc_throttle_mode_smooth_from_bottom(monkeypatch):
    monkeypatch.setitem(pi_live.DRIVE, "lim", {"vx": (-1.5, 11.0), "vy": (-0.5, 0.5), "wz": (-1.0, 1.0)})
    a = _args(deadzone=0.06, vx_throttle=True)
    assert pi_live.map_axes(a, {1: 1.0})[0] == 0.0            # stick at bottom -> signed -1 -> throttle 0
    assert 0.0 < pi_live.map_axes(a, {1: 0.84})[0] < 0.5      # just above bottom dead zone
    assert pi_live.map_axes(a, {1: -1.0})[0] == 11.0          # stick at top -> signed +1 -> full forward


def test_organiser_rc_0to1_and_linear_modes(monkeypatch):
    monkeypatch.setitem(pi_live.DRIVE, "lim", {"vx": (-1.5, 11.0), "vy": (-0.5, 0.5), "wz": (-1.0, 1.0)})

    # imp.txt line 11: 0..1 throttle -> 0..vx_max with zero smoothing assistance
    a_org = _args(deadzone=0.06, vx_throttle=True)
    a_org.rc_map = "org_0to1"
    assert pi_live.map_axes(a_org, {1: 1.0})[0] == 0.0        # bottom -> u=0 -> 0.0
    assert pi_live.map_axes(a_org, {1: 0.0})[0] == 5.5        # mid -> u=0.5 -> 0.5 * 11.0 = 5.5
    assert pi_live.map_axes(a_org, {1: -1.0})[0] == 11.0      # top -> u=1.0 -> 11.0

    # Raw affine [-1, 1] -> [lo, hi]: exposes asymmetric deploy.yaml midpoint drift (+4.75 m/s at center!)
    a_lin = _args(deadzone=0.0)
    a_lin.rc_map = "org_linear"
    assert pi_live.map_axes(a_lin, {1: 0.0})[0] == pytest.approx(4.75, abs=2e-3)
