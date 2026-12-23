"""xfarm 3.0 deploy wrapper: indices, identity when off, slew limit, CPG clock.
(Sim check, suite v1.2.2, 3 m/s sprint: Aux-PPO stageA start-up torque > 80 % went from 0.32 s
to 0.00 s at -0.06 m/s; push-recovery saturation is in the legs and needs training.)"""

import math

import pytest

from xfarm.deploy_wrap import GOVERNOR, newest_index, _module

ORDER = ("velocity_commands", "base_ang_vel", "projected_gravity", "joint_pos_rel", "joint_vel_rel",
         "last_action", "pose_commands")


def test_indices_match_the_360_and_600_layouts():
    assert [newest_index(ORDER, 6, t, i) for t, i in
            (("velocity_commands", 0), ("projected_gravity", 0), ("last_action", 3))] == [15, 51, 329]
    assert newest_index(ORDER, 10, "velocity_commands", 0) == 27


def _wrapped(gov, cpg):
    torch = pytest.importorskip("torch")

    class Const(torch.nn.Module):
        def forward(self, obs):
            out = torch.zeros(obs.shape[0], 16)
            out[:, 3::4] = 8.0           # full wheel forward
            return out

    idx = {"cmd": 15, "gx": 51, "prev_wheel": 329}
    base_cpg = {"enabled": False, "f0": 1.5, "kf": 0.4, "f_min": 1.5, "f_max": 4.0, "v0": 3.0, "v_on": 3.0,
                "v_off": 3.6, "amp_thigh": 0.15, "amp_thigh_k": 0.10, "amp_thigh_max": 0.5, "amp_calf": 0.1,
                "amp_calf_k": 0.08, "amp_calf_max": 0.35, "calf_lag": 0.2}
    m = torch.jit.script(_module(torch.jit.script(Const()), idx, {**GOVERNOR, **gov}, {**base_cpg, **cpg},
                                 [0.125, 0.25, 0.25, 5.0], 0.02))
    return torch, m


def test_off_is_identity_and_slew_limits_the_start():
    torch, m = _wrapped({"enabled": False}, {})
    x = torch.zeros(2, 360); x[:, 15] = 3.0
    assert torch.allclose(m(x)[:, 3::4], torch.full((2, 4), 8.0))
    torch, m = _wrapped({}, {})
    dw = GOVERNOR["a_max"] / (0.086 * 5.0) * 0.02
    assert torch.allclose(m(x)[:, 3::4], torch.full((2, 4), dw), atol=1e-6)   # prev wheel action 0
    x[:, 17] = 0.5                                                           # turning: untouched
    assert torch.allclose(m(x)[:, 3::4], torch.full((2, 4), 8.0))


def test_cpg_adds_the_trot_above_its_speed_and_keeps_a_clock():
    torch, m = _wrapped({"enabled": False}, {"enabled": True})
    x = torch.zeros(1, 360); x[0, 15] = 3.6                                  # gate fully on
    m.reset(); a0 = m(x); a1 = m(x)
    assert float(a0[0, 1]) == pytest.approx(0.0, abs=1e-6)                   # sin(0) at t = 0
    f = 1.5 + 0.4 * 0.6
    assert float(a1[0, 1]) == pytest.approx((0.15 + 0.10 * 0.6) * math.sin(2 * math.pi * f * 0.02) / 0.25, rel=1e-4)
    x[0, 15] = 2.0
    m.reset(); assert float(m(x)[0, 1]) == 0.0                               # below v_on: off
